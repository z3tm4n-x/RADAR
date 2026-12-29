"""Join the local campaign, compare all pairs and retain explicit exclusions."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from radar.core.display_units import DAYS_PER_YEAR, SECONDS_PER_DAY
from radar.sep.model import ost_sep_table_ions
from scripts.run_comparison410 import SCENARIOS, validate
from scripts.spectral_metrics410 import Curve, compare, ratio

GEO = "K46_01_GEO_P010"
HEO = "K46_02_HEO_P010"
EXTRA = {"capture_002_equatorial": "EQ35786", "cosrad_1600_20261214": "EQ1600"}
THRESHOLDS = {
    "electron": (0.1, 0.5, 1, 2, 5),
    "proton": (1, 10, 30, 100, 300, 1000, 10000),
    "ion": (1, 10, 30, 100, 300, 1000, 10000),
    "hze_let": (0.01, 0.1, 1, 3, 5, 10, 20, 40, 60),
    "proton_let": (0.002, 0.01, 0.1, 0.3, 0.5),
}


def l_cases(table):
    _, group, number, *_ = table.split(".")
    if group == "4":
        return [("LEO400_60", "LEO800_60", "LEO1500_60", "LEO3000_60",
                 "LEO7000_60", HEO)[(int(number) - 1) // 2]]
    return {"1": ["LEO400_516"], "2": ["LEO400_98"], "3": [GEO, HEO]}[group]


def proposals(ref):
    """Offer two hypotheses for a daily orbital maximum, never silently relabel it."""
    if "run" in ref:
        name = ref["run"]
        run = EXTRA.get(name, name.removeprefix("capture_"))
        if ref["mode"] == "daily":
            yield run, "peak", "orbital_vs_peak", 1, 1 / SECONDS_PER_DAY
            yield run, "fluence", "orbital_vs_mean", 1 / (DAYS_PER_YEAR * SCENARIOS[run].years), 1
        else:
            yield run, ref["mode"], "same_statistic", 1, 1
    elif ref["id"].startswith("К."):
        yield f"{ref['id']}:{ref['column']}", "fluence", "typical_orbit", 1, 1
    else:
        for run in l_cases(ref["id"]):
            if ref["mode"] == "daily":
                yield run, "fluence", "class_mean", 1 / (DAYS_PER_YEAR * SCENARIOS[run].years), 1
            else:
                yield run, "peak", "class_peak", 1, 1


def key(row, run, mode):
    return run, mode, row["depth"], row["source"], row["kind"], row.get("z")


def combined_let(heavy, proton):
    """Superpose the histograms, conserving the counts on each finite native support."""
    for field in ("run", "source", "depth", "mode", "x_unit", "y_unit"):
        if heavy[field] != proton[field]:
            raise ValueError(f"Incompatible LET components: {field}")
    a, b = [Curve.read(row) for row in (heavy, proton)]
    if not (a.binned and b.binned and a.axis[0] <= b.axis[0] < b.axis[-1] <= a.axis[-1]):
        raise ValueError("Expected nested LET histograms")
    if a.missing.any() or b.missing.any():
        raise ValueError("Cannot combine spectra with unknown channels")
    grid = np.union1d(a.axis, b.axis)
    left = grid[:-1]
    density = a.y[np.searchsorted(a.axis, left, side="right") - 1].copy()
    mask = (left >= b.axis[0]) & (left < b.axis[-1])
    density[mask] += b.y[np.searchsorted(b.axis, left[mask], side="right") - 1]
    return dict(heavy, kind="mixed_let", x=((left + grid[1:]) / 2).tolist(),
                edges=grid.tolist(), y=density.tolist())


def sep_display_zeros(series):
    """Only for the fixed B.9 campaign; never infer a zero from a missing file."""
    ions = ost_sep_table_ions()
    required = {r.z for r in ions if r.relative_abundance > 0}
    for mode in ("peak", "fluence"):
        active = [r for r in series if r["source"] == "sep" and r["kind"] == "ion"
                  and r["depth"] is None and r["mode"] == mode]
        if len(active) != len(required) or {r["z"] for r in active} != required:
            raise ValueError("Incomplete B.9 active roster")
        base = active[0]
        if any(r["x"] != base["x"] or r["edges"] is not None for r in active):
            raise ValueError("Expected common SEP point grid")
        for ion in ions:
            if ion.relative_abundance == 0:
                yield dict(base, z=ion.z, y=[0.] * len(base["x"]), status="model_zero",
                           table=f"sep_b9_zero_{ion.symbol}_{mode}")


def load_models(read):
    models = {}
    for stem in ("k_erb_fast", "k_sep", *("radar_" + r for r in SCENARIOS)):
        report = read(stem)
        if report["version"] != "0.2.1":
            raise ValueError(f"{stem}: unexpected generation of RADAR")
        if stem.startswith("radar_"):
            case = SCENARIOS[stem.removeprefix("radar_")]
            if report["scenario"] != vars(case):
                raise ValueError(f"{stem}: mismatched inputs")
            for mode in ("peak", "cumulative"):
                validate([r for r in report["series"] if (r["mode"] == "peak") == (mode == "peak")],
                         mode)
        else:
            if report["mission"] != dict(launch_year=2026, lifetime_years=10,
                                         sep_exceedance_probability=0.1, solar_activity_level="mean"):
                raise ValueError(f"{stem}: unexpected mission")
            if report["kp"] != 3 or len(report["series"]) != (46 if stem == "k_sep" else 92):
                raise ValueError(f"{stem}: incomplete orbit set or incorrect Kp")
        series = report["series"]
        if stem.startswith("radar_"):
            series = [*series, *sep_display_zeros(series)]
        for r in series:
            k = key(r, r["run"], r["mode"])
            if k in models:
                raise ValueError(f"Duplicated spectrum: {k}")
            if "scenario" in report and r["run"] != stem.removeprefix("radar_"):
                raise ValueError(f"Unexpected run: {k}")
            gaps = r.get("radbelt_unavailable_bins_zero_based")
            if gaps and r["depth"] is None:
                r["unavailable"] = [int(i) for i in gaps.split(",")]
            r["diagnostic_limits"] = bool(report.get("diagnostic_limits"))
            models[k] = r
    for k, row in list(models.items()):
        if row["kind"] == "hze_let":
            prefix = k[:4]
            models[(*prefix, "mixed_let", None)] = combined_let(
                row, models[(*prefix, "proton_let", None)]
            )
    return models


def hypotheses(series):
    for ref in series:
        yield ref
        if ref["kind"] == "hze_let":
            yield dict(ref, kind="mixed_let")


def let_low_band(origin, series):
    """Integral below the first occupied CATIMA heavy-ion bin, once per printed column.

    The fixed cut is just below 10^-2.2, not a universal physical limit.
    Compare use of native edges and two interpolation laws on the same support.
    """
    cut = 0.00630
    for r in series:
        if r["kind"] != "hze_let":
            continue
        curve = Curve.read(r)
        if not curve.axis[0] < cut < curve.axis[-1] or curve.missing.any() or curve.binned:
            raise ValueError("Expected complete printed LET points straddling the control cut")
        grid = np.union1d(curve.axis, [cut])
        low = grid[1:] <= cut

        def fraction(power):
            area, _ = curve.areas(grid, power)
            return ratio(float(area[low].sum()), float(area.sum()))

        yield dict(origin=origin, run=r.get("run"), ref=r.get("file", r.get("id")),
                   source=r["source"], column=r["column"], depth=r["depth"], mode=r["mode"],
                   lo=grid[0], cut=cut, hi=grid[-1], fraction=fraction(True),
                   linear_fraction=fraction(False))


def store_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        if rows:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter=";")
            writer.writeheader()
            writer.writerows(rows)


def describe(m):
    if "orbit" in m:
        o = m["orbit"]
        return (f"{o['perigee_altitude_km']:g}/{o['apogee_altitude_km']:g} км · "
                f"{o['inclination_deg']:g}° · ω={o['argument_of_perigee_deg']:g}° · 2026")
    c = SCENARIOS[m["run"]]
    return (f"{c.perigee}/{c.apogee} км · {c.inclination:g}° · {c.year} · "
            f"{c.years} г. · P={c.q:g}")


def chart_book(output, matches, bands, plots):
    """Keep the original native supports; round only the standalone screen copy."""
    curves = []
    index = {}
    rows = []

    def series(row, factor):
        x = row.get("edges") or row["x"]
        k = id(x), id(row["y"]), factor
        if k not in index:
            index[k] = len(curves)
            mask = set(row.get("unavailable", []))
            curves.append([[float(f"{v:.10g}") for v in x],
                           [0 if i in mask else float(f"{v * factor:.8g}")
                            for i, v in enumerate(row["y"])], bool(row.get("edges"))])
        return index[k]

    for r, (model, other) in zip(matches, plots, strict=True):
        rows.append(dict(r, orbit=describe(model), bands=[],
                         model=series(model, r["model_scale"]), other=series(other, r["ref_scale"])))
    for band in bands:
        rows[band["pair"] - 1]["bands"].append([band[name] for name in
            ("lo", "hi", "radar", "reference", "ratio", "linear_ratio")])
    payload = json.dumps(dict(rows=rows, curves=curves), separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("spectra410.html").read_text(encoding="utf-8")
    (output / "spectra.html").write_text(template.replace("@@JSON@@", payload), encoding="utf-8")


def triangle(matches, plots):
    """Same RADAR run, same Al, same boundaries for all three integrals.

    Compare daily orbital maxima only as a proxy for L.3 peak/L.4 mean.
    For K.3.4 retain both q settings to identify sensitivity to the input.
    """
    cos = {}
    for r, pair in zip(matches, plots, strict=True):
        if r["origin"] != "cosrad" or r["kind"] == "ion" or not r["run"].startswith("K46"):
            continue
        if r["depth"] is None:
            if r["native"] != "fluence":
                continue
        elif r["test"] != ("orbital_vs_mean" if r["source"] == "erb" else "orbital_vs_peak"):
            continue
        cos[key(r, r["run"], r["model_mode"])] = (r, *pair)
    for r, (_, ost) in zip(matches, plots, strict=True):
        if r["origin"] != "ost":
            continue
        if r["depth"] is None:
            if r["ref"].endswith(".1") and r["column"] == (16 if r["source"] == "sep" else 17):
                runs = [GEO]
            elif r["ref"].endswith(".4") and r["column"] == 0:
                runs = [k for k in SCENARIOS if "_HEO_" in k] if r["source"] == "sep" else [HEO]
            else:
                continue
        else:
            if r["run"] not in (GEO, HEO) or r["native"] != ("daily" if r["source"] == "erb" else "peak"):
                continue
            runs = [r["run"]]
        for run in runs:
            found = cos.get(key(r, run, r["model_mode"]))
            if not found:
                continue
            c, model, archive = found
            curves = [Curve.read(model, c["model_scale"]), Curve.read(archive, c["ref_scale"]),
                      Curve.read(ost)]
            lo, hi = max(q.axis[0] for q in curves), min(q.axis[-1] for q in curves)
            for cut in (None, *THRESHOLDS[r["kind"].replace("mixed", "hze")]):
                start = lo if cut is None else cut
                if not lo <= start < hi:
                    continue
                values = []
                for curve in curves:
                    axis = curve.axis
                    grid = np.r_[start, axis[(axis > start) & (axis < hi)], hi]
                    areas, missing = curve.areas(grid)
                    values.append(None if missing.any() else float(areas.sum()))
                a, b, d = values
                yield dict(run=run, ost_table=r["ref"], cos_file=c["ref"], depth=r["depth"],
                           kind=r["kind"], source=r["source"], test=c["test"], threshold=cut,
                           lo=start, hi=hi, radar=a, cosrad=b, ost=d,
                           radar_cosrad=ratio(a, b) if a is not None else None,
                           cosrad_ost=ratio(b, d), radar_ost=ratio(a, d) if a is not None else None)


def campaign(folder, output):
    files = {}

    def read(stem):
        path = folder / (stem + ".json")
        raw = path.read_bytes()
        files[path.name] = sha256(raw).hexdigest()
        return json.loads(raw)

    models = load_models(read)
    matches, bands, skipped, plots, low_band = [], [], [], [], []
    output.mkdir(parents=True, exist_ok=False)
    with (output / "differential.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["pair", "left", "right", "radar", "reference", "ratio"])
        for origin, expected in (("ost", 462), ("cosrad", 2843)):
            references = read(origin)["series"]
            if len(references) != expected:
                raise ValueError(f"Unexpected {origin} series count")
            low_band.extend(let_low_band(origin, references))
            for ref in hypotheses(references):
                for run, mode, test, scale, unit in proposals(ref):
                    k = key(ref, run, mode)
                    info = dict(origin=origin, ref=ref.get("id", ref.get("file")),
                                column=ref["column"], run=run, test=test, source=ref["source"],
                                kind=ref["kind"], z=ref.get("z"), depth=ref["depth"],
                                native=ref["mode"], model_mode=mode, model_scale=scale, ref_scale=unit)
                    if k not in models:
                        raise ValueError(f"Unexpected missing product: {k}")
                    m = models[k]
                    a, b = Curve.read(m, scale), Curve.read(ref, unit)
                    result = compare(a, b, THRESHOLDS[ref["kind"].replace("mixed", "hze")])
                    if result is None:
                        skipped.append(dict(**info, reason="disjoint_support"))
                        continue
                    stats, cuts, details = result
                    pid = len(matches) + 1
                    for left, right, y, z in details:
                        writer.writerow([pid, left, right, y, z, ratio(y, z)])
                    matches.append(dict(pair=pid, **info, **stats, **cuts[0], status=m["status"],
                                        limits=m["diagnostic_limits"], flags=" / ".join(ref.get("flags", [])),
                                        input_gaps=m.get("radbelt_unavailable_bins_zero_based", ""),
                                        map_support=m.get("radbelt_map_support", ""),
                                        model_min=a.axis[0], model_max=a.axis[-1],
                                        ref_min=b.axis[0], ref_max=b.axis[-1]))
                    bands.extend(dict(pair=pid, **cut) for cut in cuts)
                    plots.append((m, ref))
    for title, rows in (("spectra", matches), ("thresholds", bands), ("excluded", skipped)):
        store_csv(output / (title + ".csv"), rows)
    if len(matches) != 4931 or skipped or sum(r["status"] == "model_zero" for r in matches) != 72:
        raise ValueError("Check missing products or changed spectral support")
    chart_book(output, matches, bands, plots)
    store_csv(output / "let_low_band.csv", low_band)
    store_csv(output / "triangle.csv", list(triangle(matches, plots)))
    manifest = dict(inputs=files, pairs=len(matches), exclusions=len(skipped), diagnostic_only=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(len(matches), "pairs;", len(skipped), "excluded")
    return matches, bands, plots


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    opts = cli.parse_args()
    campaign(opts.folder, opts.output)
