"""Reconcile the legacy fold and its signed MT3 correction on identical physical bins."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Any

from radar.validation.report_io import write_new_json_report

DEFAULT = Path(__file__).resolve().parents[1] / "outputs/validation"
SHIELDS = (0.0, 0.01, 0.1, 1.0, 3.0, 10.0)
Row = dict[str, Any]


def metrics(coarse: list[float], fine: list[float]) -> Row:
    if (
        not coarse
        or len(coarse) != len(fine)
        or not all(isfinite(x) and x >= 0 for x in (*coarse, *fine))
    ):
        raise ValueError("Invalid counts or inconsistent histogram sizes.")
    a, b = fsum(coarse), fsum(fine)
    return {
        "integral_coarse": a,
        "integral_fine": b,
        "abs_integral_difference_over_fine": abs(a - b) / b if b else None,
        "count_l1_over_fine": fsum(abs(x - y) for x, y in zip(coarse, fine, strict=True)) / b
        if b
        else None,
        # Compare shapes AFTER normalising away each spectrum's total.
        "shape_total_variation": 0.5
        * fsum(abs(x / a - y / b) for x, y in zip(coarse, fine, strict=True))
        if a and b
        else None,
        "new_positive_bins": sum(x == 0 < y for x, y in zip(coarse, fine, strict=True)),
        "lost_positive_bins": sum(y == 0 < x for x, y in zip(coarse, fine, strict=True)),
    }


def read(path: Path) -> tuple[Row, str]:
    raw = path.read_bytes()
    obj: Row = json.loads(gzip.decompress(raw))
    return obj, hashlib.sha256(raw).hexdigest()


def compare(original: Row, delta: Row) -> list[Row]:
    if (
        original["schema"] != "radar.stage4.secondary_centre_batch.v1"
        or original["preflight"] is not False
        or original["status"] != "INCOMPLETE"
        or original["physical_accuracy_verified"] is not False
        or original["mt3_policy"] != "legacy_complete_mapped_output_bin_or_unity"
        or (original["depth_steps"], original["survival_steps"]) != (24, 64)
        or original["source_grid_levels"] != [2, 4]
        or delta["schema"] != "radar.stage4.secondary.mt3.batch_delta.v1"
        or delta["status"] != "INCOMPLETE"
        or delta["first_generation_only"] is not True
        or delta["no_cm_to_lab"] is not True
        or (delta["maximum_birth_histogram_edge_mev"], delta["mt3_upper_mev"]) != (185.8433, 200.0)
        or original["normative_export_allowed"] is not False
        or delta["normative_export_allowed"] is not False
        or delta["added_reaction_coverage"] is not False
        or delta["uncovered_primary_attenuation_changed"] is not False
        or delta["time_multiplier"] != "none"
    ):
        raise ValueError("Wrong policies or a preflight instead of an evaluated response.")
    fixed_edges = delta["output_edges_mev"]
    if (
        len(fixed_edges) != 82
        or not all(isfinite(x) and x > 0 for x in fixed_edges)
        or not all(a < b for a, b in zip(fixed_edges, fixed_edges[1:]))
    ):
        raise ValueError("Expected 81 complete finite exit bins.")
    sets = [{j["shield_g_cm2"]: j for j in obj["jobs"]} for obj in (original, delta)]
    if any(
        len(o["jobs"]) != 6 or set(s) != set(SHIELDS)
        for o, s in zip((original, delta), sets, strict=True)
    ):
        raise ValueError("Incomplete thickness inventory.")
    result = []
    keys = set(
        product(("LEO", "GEO", "HEO"), ("gcr", "sep", "erb"), ("peak", "cumulative"), (2, 4))
    )
    for d in SHIELDS:
        j, k = (s[d] for s in sets)
        if (
            j["energies_sha256"] != k["centres_sha256"]
            or j["physical_response_calls"] != k["distinct_input_centres"]
            or j["depth_crossings"] != k["depth_crossings"]
        ):
            raise ValueError("Different incident responses or depth partition.")
        ledgers = [
            {(r["orbit"], r["source"], r["mode"], r["level"]): r for r in i["rows"]} for i in (j, k)
        ]
        if any(
            set(book) != keys or len(job["rows"]) != len(keys)
            for book, job in zip(ledgers, (j, k), strict=True)
        ):
            raise ValueError("Incomplete or duplicated source roster.")
        for orbit, src, mode in sorted({q[:3] for q in keys}):
            corrected = []
            legacy = []
            for level in (2, 4):
                old, change = (book[orbit, src, mode, level] for book in ledgers)
                if (
                    old["xy_sha256"] != change["xy_sha256"]
                    or old["edges_mev"] != fixed_edges
                    or old["unit"] != change["unit"]
                    or old["time_factor"] != "none"
                    or (old["shield_g_cm2"], change["shield_g_cm2"]) != (d, d)
                    or old["unit"] != ("cm^-2 s^-1" if mode == "peak" else "cm^-2")
                ):
                    raise ValueError("Mismatched sources, units or bin boundaries.")
                v, diff = old["counts"], change["delta_counts"]
                if (
                    len(v) != 81
                    or len(diff) != 81
                    or old["integral"] != fsum(v)
                    or change["delta_integral"] != fsum(diff)
                    or not all(isfinite(y) and y <= 0 for y in diff)
                ):
                    raise ValueError(
                        "Invalid histogram or nonphysical positive attenuation correction."
                    )
                if any(
                    not isclose(p * (b - a), n, rel_tol=3e-15)
                    for p, n, a, b in zip(
                        old["density_per_mev"], v, fixed_edges[:-1], fixed_edges[1:], strict=True
                    )
                ):
                    raise ValueError("Reported density does not reconstruct bin counts.")
                corrected.append([x + y for x, y in zip(v, diff, strict=True)])
                legacy.append(v)
            lc, cc = metrics(*legacy), metrics(*corrected)
            if d == 0 and any((*legacy[0], *legacy[1], *corrected[0], *corrected[1])):
                raise ValueError("Nonzero secondary production without aluminium.")
            if src == "erb" and legacy[0] != legacy[1]:
                raise ValueError("Native ERB input grid was not held fixed.")
            result.append(
                {
                    "orbit": orbit,
                    "source": src,
                    "mode": mode,
                    "shield_g_cm2": d,
                    "unit": old["unit"],
                    "independent_source_refinement": src != "erb",
                    "legacy_grid": lc,
                    "split_grid": cc,
                    "split_minus_legacy_fine": fsum(diff),
                    "split_effect_over_legacy": fsum(diff) / fsum(v) if fsum(v) else None,
                    "fine_split_counts": corrected[1],
                    "omitted_reaction_input_fraction": old[
                        "entire_centre_path_outside_reaction_support"
                    ]
                    / old["incident_mass_centres"]
                    if d and old["incident_mass_centres"] > 0
                    else None,
                }
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix", type=Path, default=DEFAULT / "secondary_batch_matrix_20261203a.json.gz"
    )
    parser.add_argument(
        "--delta", type=Path, default=DEFAULT / "secondary_batch_mt3_delta_20261203a.json.gz"
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    m, msha = read(a.matrix)
    delta, dsha = read(a.delta)
    out = {
        "schema": "radar.stage4.secondary.batch_comparison.v1",
        "matrix_sha256": msha,
        "delta_sha256": dsha,
        "output_edges_mev": delta["output_edges_mev"],
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "window": "81 complete output bins only; CM treated as LAB; no missing yields estimated",
        "rows": compare(m, delta),
    }
    write_new_json_report(a.output, out)


if __name__ == "__main__":
    main()
