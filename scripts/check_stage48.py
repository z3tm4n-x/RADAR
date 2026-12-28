"""4.8: replay pinned M2 ion inputs, cross-check LET preimages and audit both installations."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from radar.aggregate_outputs import aggregate_output_table
from radar.core.products import SpectrumProduct
from radar.core.profiles import ERB_PROJECT_PROFILES
from radar.core.types import AssessmentMode, RadiationProductKind
from radar.data.audit import DataAuditScope, audit_normative_resources
from radar.erb.irbem import SPACEPY_VERSION, irbem_binary_sha256
from radar.erb.irene_cli import verify_installation
from radar.pipelines.catima_hze import calculate_catima_hze_products
from radar.report_io import write_new_json_report
from radar.shielding.hze_policy import load_default_catima
from radar.shielding.let_combined import combine_hze_let_spectra
from radar.validation.proton_grid_sources import spectrum_from_json

M2 = "5ad54334103a073d2c97d5426a20c5c10c90e77928ca0a72af17a0b029f85a49"
CATIMA = "a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283"
IRBEM_WIN = "2b453e2fe1aeec21e53dc5686d9b8f21ca827007ec53f980b93784edf18dd417"
THRESHOLDS = (1.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0)
DEPTHS = (0.0, 0.01, 0.1, 1.0, 3.0, 10.0)
ZERO = {84, 85, 86, 87, 88, 89, 91}


def require(condition, context):
    if not condition:
        raise ValueError(f"4.8 check failed: {context}")


def preimages(table, depth):
    """Split all Si segments at threshold crossings, then lift boundaries through Al."""
    energy, let = np.array(table.si_energy), np.array(table.si_electronic_let)
    cuts = [energy]
    for threshold in THRESHOLDS:
        mask = (let[1:] > threshold) & (let[:-1] < threshold)
        mask |= (let[1:] < threshold) & (let[:-1] > threshold)
        cuts.append(
            energy[:-1][mask]
            + np.diff(energy)[mask] * ((threshold - let[:-1][mask]) / np.diff(let)[mask])
        )
    exits = np.unique(np.concatenate(cuts))
    midpoints = (exits[1:] + exits[:-1]) / 2
    groups = np.searchsorted(THRESHOLDS, np.interp(midpoints, energy, let), side="right")
    entries = (
        exits
        if not depth
        else np.array(
            [
                table.energy_at_range(
                    min(table.max_anchored_range_g_cm2, table.range_at_energy(e) + depth)
                )
                for e in exits.tolist()
            ]
        )
    )
    require(np.all(np.diff(entries) >= 0), "non-monotone Al preimages")
    return entries, groups


def integrate(source, entries, groups):
    """Count in incident energy only. No RADAR transport, LET binning or source integrator."""
    x = np.array(source.x)
    require(source.ordinate_basis.value == "point_sample" and x[-1] <= entries[-1], "M2 support")
    nodes = np.union1d(x, entries[(entries > x[0]) & (entries < x[-1])])
    y = np.interp(nodes, x, source.y)
    weights = 0.5 * (y[1:] + y[:-1]) * np.diff(nodes)
    indices = np.searchsorted(entries, nodes[:-1], side="right") - 1
    ok = indices >= 0
    counts = np.bincount(groups[indices[ok]], weights=weights[ok], minlength=8)
    return counts, weights[~ok].sum(), weights.sum()


def replay(scenarios, tables):
    cache = {}
    mixtures = []
    errors = defaultdict(float)
    n = zeros = 0
    edges = (0.0, *THRESHOLDS, 1000.0)
    require(max(max(t.si_electronic_let) for t in tables.values()) < edges[-1], "LET window")
    for sc in scenarios:
        for lv in sc["levels"]:
            label = (sc["scenario"], lv["level"])
            print("Checking", label, flush=True)
            saved = {(c["key"], c["shield_g_cm2"]): c for c in lv["hze_cases"]}
            groups = defaultdict(list)
            check = defaultdict(lambda: np.zeros(7))
            require(len(saved) == 230 * len(DEPTHS), label)
            for item in lv["on_orbit_sources"]:
                key = item["key"]
                name, mode, species = key.split(":")
                z = int(species)
                if z == 1:
                    continue
                raw = item["product"]
                s = spectrum_from_json(raw["spectrum"])
                require(
                    s.x[0] >= 0.01 and s.source.value == name and s.species.atomic_number == z, key
                )
                p = SpectrumProduct(RadiationProductKind(raw["kind"]), s, raw["label"])
                result = calculate_catima_hze_products(
                    products=(p,),
                    tables=tables,
                    thicknesses_g_cm2=DEPTHS,
                    assessment_mode=AssessmentMode(mode),
                    let_edges=edges,
                )
                for case in result.cases:
                    depth = case.thickness_g_cm2
                    ref = saved.pop((key, depth))
                    tag = (*label, key, depth)
                    if z in ZERO:
                        require(
                            case.source_zero_by_model
                            and not any(s.y)
                            and ref["missing_pair"]
                            and not case.let_result
                            and not case.transport,
                            tag,
                        )
                        zeros += 1
                        continue
                    tab = tables[z]
                    if (z, depth) not in cache:
                        cache[z, depth] = preimages(tab, depth)
                    expected, low, total = integrate(s, *cache[z, depth])
                    spectrum = case.let_result.spectrum
                    ledger = case.transport.ledger
                    actual = np.diff(edges) * spectrum.y
                    require(
                        spectrum.bin_edges == edges
                        and s.mission_duration_s == spectrum.mission_duration_s
                        and spectrum.assessment_mode == s.assessment_mode,
                        tag,
                    )
                    if not depth:
                        require(
                            case.energy_product.spectrum.y == s.y
                            and case.energy_product.spectrum.x == s.x,
                            tag,
                        )
                    counts = actual[:0:-1].cumsum()[::-1]
                    independent = expected[:0:-1].cumsum()[::-1]
                    baseline = [ref["values"][f"let_ge_{t:g}"] for t in THRESHOLDS]
                    deviations = {
                        "bin": max(abs(actual - expected)),
                        "threshold": max(abs(counts - independent)),
                        "low": abs(low - ledger.unresolved_low_residual_integral),
                        "balance": abs(actual.sum() + low - total),
                        "replay": max(abs(counts - baseline)),
                    }
                    for quantity, delta in deviations.items():
                        require(delta <= 1e-10 * total, (tag, quantity, delta, total))
                        errors[quantity] = max(
                            errors[quantity], float(delta / total) if total else 0.0
                        )
                    groups[mode, depth, name].append(case.let_product)
                    check[mode, depth] += independent
                    n += 1
            require(not saved and len(groups) == 24 and len(check) == 12, label)
            for mode, depth in sorted(check):
                aggregates = []
                for source, size in (("gcr", 84), ("sep", 24)):
                    items = groups[mode, depth, source]
                    require(len(items) == size, (label, mode, depth, source))
                    summed = combine_hze_let_spectra(hze_let_spectra=(p.spectrum for p in items))
                    aggregates.append(SpectrumProduct(items[0].kind, summed, source))
                output = aggregate_output_table(
                    products=aggregates, mode=AssessmentMode(mode), thickness=depth, hze=True
                )
                meta = dict(output.metadata)
                require(
                    meta["completeness"] == "incomplete"
                    and tuple(json.loads(meta["bin_edges"])) == edges,
                    (label, mode, depth),
                )
                bins = np.diff(edges) * [row.cells[1] for row in output.rows]
                vector = bins[:0:-1].cumsum()[::-1]
                other = check[mode, depth]
                require(np.allclose(vector, other, rtol=1e-8, atol=0), (*label, mode, depth))
                mixtures.append(
                    dict(
                        orbit=label[0],
                        level=label[1],
                        mode=mode,
                        depth=depth,
                        counts=vector.tolist(),
                        reference=other.tolist(),
                    )
                )
    require((n, zeros) == (11664, 756), (n, zeros))
    levels = {
        (r["orbit"], r["mode"], r["depth"], r["level"]): np.array(r["counts"]) for r in mixtures
    }
    pairs = [(v, levels[o, m, d, 4]) for (o, m, d, level), v in levels.items() if level == 2]
    require(
        len(pairs) == 36 and all(np.all((a > 0) & (b > 0)) for a, b in pairs), "mixture support"
    )
    worst = max(float(np.max(abs(a - b) / b)) for a, b in pairs)
    require(worst < 0.01, "mixture grid 2 -> 4")
    return dict(
        transported=n,
        model_zero=zeros,
        max_absolute_error_over_input=errors,
        max_relative_grid_change_2_to_4=worst,
        thresholds=THRESHOLDS,
        mixtures=mixtures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    blob = args.archive.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == M2, "M2 archive SHA-256")
    options = load_default_catima()
    require(options.dataset.sha256 == CATIMA, "CATIMA dataset SHA-256")
    require(irbem_binary_sha256() == IRBEM_WIN, "local Windows IRBEM build")
    verify_installation()
    audits = {}
    for model, profile in ERB_PROJECT_PROFILES.items():
        audit = audit_normative_resources(
            strict=True, scope=DataAuditScope.for_profile(profile), hze_transport=options
        )
        require(
            audit.audited_inputs_intact
            and not audit.release_ready
            and audit.error_count == (7 if model == "AE8/AP8" else 3),
            model,
        )
        audits[model] = json.loads(audit.to_json())
    checks = replay(json.loads(gzip.decompress(blob))["scenarios"], options.dataset.tables_by_z)
    print(checks["max_absolute_error_over_input"])
    write_new_json_report(
        args.report,
        dict(
            archive_sha256=M2,
            catima_sha256=CATIMA,
            irbem_windows_sha256=IRBEM_WIN,
            spacepy=SPACEPY_VERSION,
            irene="1.58.001",
            audits=audits,
            let_checks=checks,
            status="INCOMPLETE",
            normative_export_allowed=False,
        ),
    )


if __name__ == "__main__":
    main()
