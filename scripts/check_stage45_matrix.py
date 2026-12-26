"""Audit the full set of Step 4.5 secondaries. No interpolation between exit grids."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path

from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum
from radar.core.types import SpectrumCompleteness
from radar.shielding.proton_al_secondary import combine_primary_and_secondary_proton_spectra
from radar.shielding.proton_let_diagnostic import calculate_proton_let_diagnostic
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.validation.report_io import write_new_json_report
from scripts import check_stage45_identity as primary
from scripts import stage45_erb_inputs as erb
from scripts.run_stage45_matrix import RUNS, grids, layout, pins
from scripts.stage4_secondary_batch_operator import SHIELDS, Row, digest
from scripts.stage45_sources import load_rows


def measure(x: float, y: float) -> Row:
    if not all(isfinite(v) and v >= 0 for v in (x, y)):
        raise ValueError("Invalid count.")
    rel = abs(x - y) / y if y else None
    return dict(
        base=x,
        refined=y,
        absolute=abs(x - y),
        percent=100 * rel if rel is not None else None,
        status="UNSCORED"
        if x == y == 0
        else "PASSED"
        if rel is not None and rel < 0.01
        else "FAILED",
    )


def compare(
    a: Row,
    b: Row,
    edges: tuple[float, ...],
    native: tuple[float, ...],
    axis: str,
    run: str,
    d: float,
) -> Row:
    for key in (
        "source",
        "mode",
        "orbit",
        "unit",
        "incident_unit",
        "native_support_mev",
        "ordinate_basis",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Unpaired {key}.")
    if axis == "source":
        if (a["level"], b["level"]) != (2, 4) or a["source"] not in ("gcr", "sep"):
            raise ValueError("Not an independent pair of orbital source grids.")
    elif (a["level"], a["xy_sha256"]) != (b["level"], b["xy_sha256"]):
        raise ValueError("The fixed source changed.")
    x, y = a["counts"], b["counts"]
    if axis == "exit":
        y = [fsum(pair) for pair in zip(y[::2], y[1::2], strict=True)]
    if not (len(x) == len(y) == len(edges) - 1):
        raise ValueError("Unpaired common bins.")
    left, right = edges.index(native[0]), edges.index(native[-1])
    total = measure(a["integral"], b["integral"])
    cut = measure(a["threshold150"], b["threshold150"])
    denom = total["refined"]

    def bins(bounds: tuple[float, ...]) -> Row:
        n = zero = 0
        maximum = None
        deviations = []
        start = left
        for high in bounds[1:]:
            stop = edges.index(high, start + 1)
            u, v = fsum(x[start:stop]), fsum(y[start:stop])
            rec = measure(u, v)
            if rec["status"] == "UNSCORED":
                zero += 1
            else:
                n += 1
                if rec["percent"] is not None:
                    maximum = max(maximum or 0.0, rec["percent"])
                if rec["status"] == "FAILED":
                    deviations.append(
                        dict(
                            **rec,
                            edges_mev=(edges[start], high),
                            percent_of_integral=100 * abs(u - v) / denom if denom else None,
                        )
                    )
            start = stop
        if start != right:
            raise ValueError("Incomplete window.")
        return dict(
            scored_or_one_sided=n, both_zero=zero, max_percent=maximum, deviations=deviations
        )

    combined_results: Row = {}
    if "combined" in a or "combined" in b:
        p, q = a["combined"], b["combined"]
        details = []
        for i, (before, after) in enumerate(zip(p["counts"], q["counts"], strict=True)):
            test = measure(before, after)
            if test["status"] == "FAILED":
                details.append(
                    dict(
                        **test,
                        edges_mev=native[i : i + 2],
                        percent_of_integral=100 * abs(before - after) / q["integral"]
                        if q["integral"]
                        else None,
                    )
                )
        combined_results = dict(
            protons=measure(p["integral"], q["integral"]),
            proton_let=measure(p["let"], q["let"]),
            combined_deviations=details,
        )
    return dict(
        **combined_results,
        source=a["source"],
        orbit=a["orbit"],
        mode=a["mode"],
        unit=a["unit"],
        level=a["level"],
        run=run,
        axis=axis,
        shield_g_cm2=d,
        window_mev=(native[0], native[-1]),
        total=total,
        cut150=cut,
        channel_l1_percent=100 * fsum(abs(x[i] - y[i]) for i in range(left, right)) / denom
        if denom
        else None,
        common=bins(edges[left : right + 1]),
        native=bins(native),
    )


def validate(
    r: Row, src: Row, edges: tuple[float, ...], native: tuple[float, ...], d: float
) -> None:
    for key in (
        "source",
        "orbit",
        "mode",
        "level",
        "xy_sha256",
        "incident_unit",
        "ordinate_basis",
        "version",
        "provenance",
    ):
        if r[key] != src[key]:
            raise ValueError(f"Changed {key}.")
    counts = r["counts"]
    start, stop = edges.index(native[0]), edges.index(native[-1])
    if (
        r["unit"] != ("cm^-2" if r["mode"] == "cumulative" else "cm^-2 s^-1")
        or len(counts) != len(edges) - 1
        or any(v < 0 or not isfinite(v) for v in counts)
        or (d == 0 and any(counts))
        or r["integral"] != fsum(counts[start:stop])
        or r["below_window"] != fsum(counts[:start])
        or r["above_window"] != fsum(counts[stop:])
        or r["threshold150"] != fsum(counts[edges.index(150.0) : stop])
    ):
        raise ValueError("Incomplete or inconsistent output.")
    x, y = src["edges_mev"] or src["x"], src["y"]
    incident = fsum(
        (b - a) * (y[i] if src["edges_mev"] else (y[i] + y[i + 1]) / 2)
        for i, (a, b) in enumerate(zip(x, x[1:]))
    )
    if (
        tuple(r["native_support_mev"]) != (x[0], x[-1])
        or not isclose(incident, r["incident_point_integral"], rel_tol=5e-14)
        or not isclose(
            incident,
            fsum(
                r[k]
                for k in (
                    "in_response_domain",
                    "outside_panel_range_domain",
                    "entire_panel_path_outside_reaction_support",
                )
            ),
            rel_tol=5e-14,
        )
    ):
        raise ValueError("Unbalanced incident support.")


def combined(
    incident: Spectrum1D,
    survived: Spectrum1D,
    row: Row,
    edges: tuple[float, ...],
    tables: ShieldingNormativeTables,
) -> Row:
    """Project counts to exact source edges before combining, never interpolate centres."""
    native = survived.bin_edges
    if not native or digest((incident.x, incident.y)) != row["xy_sha256"]:
        raise ValueError("Missing or different primary input.")
    idx = [edges.index(x) for x in native]
    y = tuple(fsum(row["counts"][a:b]) / (edges[b] - edges[a]) for a, b in zip(idx, idx[1:]))
    sec = derive_spectrum(
        incident,
        x=survived.x,
        y=y,
        location=survived.location,
        shielding=survived.shielding,
        bin_edges=native,
        ordinate_basis=survived.ordinate_basis,
        model="stage45_secondary",
        transformation=TransformationStep(name="stage45_secondary", version="1"),
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=(
            *incident.incomplete_reasons,
            "Diagnostic single-generation GL4 transfer; partial coverage.",
        ),
    )
    total = combine_primary_and_secondary_proton_spectra(primary=survived, secondary=sec)
    if total.shielding is None or total.completeness != SpectrumCompleteness.INCOMPLETE:
        raise ValueError("Missing Al or qualification guard.")
    primary._balance(sec.integral_conserved(), row["integral"])
    primary._balance(total.integral_conserved(), survived.integral_conserved() + row["integral"])
    let = calculate_proton_let_diagnostic(total, tables.proton_si_let)
    if (
        not let.spectrum
        or let.covered_energy_integral is None
        or let.omitted_energy_integral is None
    ):
        raise ValueError("Missing combined diagnostic LET.")
    primary._metadata(total, let.spectrum, total.shielding.areal_density_g_cm2, let=True)
    primary._balance(let.spectrum.integral_conserved(), let.covered_energy_integral)
    primary._balance(
        total.integral_conserved(), let.covered_energy_integral + let.omitted_energy_integral
    )
    return dict(
        integral=total.integral_conserved(),
        let=let.spectrum.integral_conserved(),
        omitted=let.omitted_energy_integral,
        counts=[v * (b - a) for v, a, b in zip(total.y, native, native[1:])],
    )


def build(folder: Path) -> Row:
    roster = load_rows()
    hashes = pins()
    dom = grids(roster)
    fingerprint = digest(roster)
    comparisons = []
    files = {}
    inputs, _ = primary._mission(erb.OUTPUTS / "validation")
    inputs.update(primary._belts())
    tables = load_normative_shielding_tables(include_hze=False)
    totals = []
    for d in SHIELDS:
        sets: dict[str, list[Row]] = {}
        survived: dict[primary.Key, Spectrum1D] = {}
        for name, (sub, halves, split) in RUNS.items():
            if d == 0 and name != "base":
                continue
            path = folder / f"{d:g}_{name}.json"
            raw = path.read_bytes()
            data = json.loads(raw)
            j = data["job"]
            edges = layout(dom, split)
            if (
                data["schema"] != "radar.stage45.all_sources.v1"
                or data["pins"] != hashes
                or data["source_digest"] != fingerprint
                or data["time_factor"] != "none"
                or data["status"] != "INCOMPLETE"
                or data["normative_export_allowed"] is not False
                or data["physical_accuracy_verified"] is not False
                or data["reaction_maximum_mev"] != 200
                or j["name"] != name
                or j["shield_g_cm2"] != d
                or tuple(j["edges_mev"]) != edges
                or {s: tuple(x) for s, x in j["domains"].items()} != dom
                or j["depth_steps"] != 24
                or j["depth_crossings"] != 0
                or j["depth_budget_exceeded"] != bool(d)
                or j["physical_response_calls"] < 0
                or bool(j["physical_response_calls"]) != bool(d)
                or (j["subdivisions"], j["depth_bisections"], j["exit_subdivisions"])
                != (sub, halves - 1, split)
            ):
                raise ValueError(f"{path}: inconsistent controls.")
            files[path.name] = dict(
                sha256=sha256(raw).hexdigest(),
                seconds=j["elapsed_s"],
                calls=j["physical_response_calls"],
                entrance=j["energies_sha256"],
            )
            if sub == 1 and files[path.name]["entrance"] != files[f"{d:g}_base.json"]["entrance"]:
                raise ValueError("Non-incident refinement changed incident energies.")
            rows = j["rows"]
            sets[name] = rows
            by_key = {}
            for r, src in zip(rows, roster, strict=True):
                key = r["source"], r["orbit"], r["mode"], r["level"]
                validate(r, src, edges, dom[r["source"]], d)
                if d:
                    if key not in survived:
                        _, survived[key] = primary._positive(inputs[key], d, tables)
                    if survived[key].bin_edges != dom[key[0]]:
                        raise ValueError("Different energy windows.")
                    r["combined"] = combined(inputs[key], survived[key], r, edges, tables)
                    totals.append(
                        dict(
                            source=key[0],
                            orbit=key[1],
                            mode=key[2],
                            level=key[3],
                            unit=r["unit"],
                            run=name,
                            shield_g_cm2=d,
                            **r["combined"],
                        )
                    )
                by_key[key] = r
            if d:
                for (s, o, m, lev), a in by_key.items():
                    if lev == 2:
                        comparisons.append(
                            compare(a, by_key[s, o, m, 4], edges, dom[s], "source", name, d)
                        )
                if name != "base":
                    for a, b in zip(sets["base"], rows, strict=True):
                        comparisons.append(
                            compare(a, b, layout(dom, 1), dom[a["source"]], name, "base", d)
                        )
    if len(files) != 21 or len(comparisons) != 780 or len(totals) != 720:
        raise ValueError("Incomplete matrix.")
    return dict(
        schema="radar.stage45.all_sources_checks.v1",
        source_digest=fingerprint,
        files=files,
        combined=totals,
        comparisons=comparisons,
        status="INCOMPLETE",
        normative_export_allowed=False,
        physical_accuracy_verified=False,
        zero_secondary_checks=len(roster),
        time_factor="none",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = build(args.folder)
    write_new_json_report(args.output, result)
    for field in ("total", "cut150"):
        values = [r[field] for r in result["comparisons"]]
        print(
            field,
            {s: sum(r["status"] == s for r in values) for s in ("PASSED", "FAILED", "UNSCORED")},
        )
