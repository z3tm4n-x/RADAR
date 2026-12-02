"""Reconcile LEO v4 secondary-proton fluence when only the exit bins change.

Integrate reported bin averages on the common physical window. Separately
bound a clipped integral using only complete-bin masses and nonnegativity:
these bounds do NOT include unknown production outside the nuclear tables.
No transport is executed by this script.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal as D, localcontext
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from check_gcr_v4_secondary_pilot import read_witness
from verify_gcr_v4_secondary_source_grid import (
    SOURCE_DIGESTS,
    SETTINGS,
    reconcile,
    _counts,
    _number,
)
from radar.validation.report_io import write_new_json_report


OLD_DENSITY_SHA = "c7c6a9c0c090fa26f8e8f8c1435c8789389e014da2bfd55a839f23e569c4fea6"
NEW_EDGES_SHA = "92af6052505400b9f30b8b6e103b028ce6b97c9b1e9ce9cdf519f3210222260e"
GL4_SHA = "e4ae6d4e92480bc95e22b1683447ef017c8e5241ba60ac0dc445138fba533cd7"
WINDOW = D(1), D("79432.82347242821")
BANDS = (WINDOW[0], D(3), D(10), D(30), D(100), D(200), D(300), D(1000), WINDOW[1])


def digest(values: Any) -> str:
    return sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Mass:
    estimate: D
    lower: D
    upper: D


@dataclass(frozen=True)
class Histogram:
    edges: tuple[D, ...]
    density: tuple[D, ...]

    def __post_init__(self) -> None:
        if (
            not self.density
            or len(self.edges) != len(self.density) + 1
            or not all(v.is_finite() and v >= 0 for v in (*self.edges, *self.density))
            or any(b <= a for a, b in zip(self.edges, self.edges[1:]))
        ):
            raise ValueError("Invalid nonnegative differential histogram.")

    def band(self, lo: D, hi: D) -> Mass:
        if not self.edges[0] <= lo < hi <= self.edges[-1]:
            raise ValueError("The reported histogram must cover the whole requested band.")
        mid, lower, upper = D(0), D(0), D(0)
        for a, b, y in zip(self.edges[:-1], self.edges[1:], self.density, strict=True):
            width = min(hi, b) - max(lo, a)
            if width <= 0:
                continue
            mid += y * width
            upper += y * (b - a)
            if lo <= a and b <= hi:
                lower += y * (b - a)
        return Mass(mid, lower, upper)


def l1(a: Histogram, b: Histogram, lo: D, hi: D) -> D:
    """Integral |j2-j1| on the exact union, with no interpolation of centres."""
    if not max(a.edges[0], b.edges[0]) <= lo < hi <= min(a.edges[-1], b.edges[-1]):
        raise ValueError("Cannot compare densities outside their common support.")
    cuts = sorted({lo, hi, *(x for x in a.edges + b.edges if lo < x < hi)})
    return sum(
        (
            (right - left)
            * abs(
                a.density[bisect_right(a.edges, left) - 1]
                - b.density[bisect_right(b.edges, left) - 1]
            )
            for left, right in zip(cuts, cuts[1:])
        ),
        D(0),
    )


def _relative(value: D, reference: D) -> float | None:
    return float(value / reference) if reference else None


def compare_band(a: Histogram, b: Histogram, lo: D, hi: D) -> dict[str, Any]:
    x, y = a.band(lo, hi), b.band(lo, hi)
    if not x.upper:
        bound_result = "no_nonzero_reference"
    elif x.lower > 0 and y.lower > D(".99") * x.upper and y.upper < D("1.01") * x.lower:
        bound_result = "within_one_percent_for_all_edge_allocations"
    elif x.lower > 0 and (y.lower >= D("1.01") * x.upper or y.upper <= D(".99") * x.lower):
        bound_result = "outside_one_percent_for_all_edge_allocations"
    else:
        bound_result = "not_decided_by_complete_bin_masses"
    return {
        "energy_mev": [float(lo), float(hi)],
        "coarse": [float(x.lower), float(x.estimate), float(x.upper)],
        "fine": [float(y.lower), float(y.estimate), float(y.upper)],
        "signed_relative_to_coarse": _relative(y.estimate - x.estimate, x.estimate),
        "histogram_l1_relative_to_coarse": _relative(l1(a, b, lo, hi), x.estimate),
        "integral_check_without_subbin_shape": bound_result,
        "signed_relative_envelope_without_subbin_shape": [
            _relative(y.lower - x.upper, x.upper),
            _relative(y.upper - x.lower, x.lower),
        ],
    }


def _pair(old: dict[str, Any], new: dict[str, Any]) -> tuple[Histogram, Histogram]:
    reconcile(old)  # Previous run: pinned source arrays, coarse exit bins and counts.
    output = old["outputs"]["fine_321"]
    if digest(output["ordinate_per_mev"]) != OLD_DENSITY_SHA:
        raise ValueError("The 161-bin reference density differs from the published run.")
    for size, edges_sha in (("161", digest(old["output_edges_mev"])), ("321", NEW_EDGES_SHA)):
        layout = new["preflight_by_output"][size]
        if (
            layout["gl4_energy_sha256"] != GL4_SHA
            or layout["planned_vector_responses"] != 1212
            or layout["output_bins"] != int(size)
            or layout["output_edges_sha256"] != edges_sha
            or layout["depth_partition_budget_exceeded"] is not True
            or layout["depth_output_crossing_count"] != 0
        ):
            raise ValueError(f"{size}-bin input quadrature, exit grid or depth partition mismatch.")
    source = new["sources"]["fine_321"]
    out = new["outputs"]["fine_321"]
    if (
        new["schema"] != "radar.gcr-v4-secondary-exit-grid.v1"
        or new["transport_evaluated"] is not True
        or new["status"] != "INCOMPLETE"
        or new["normative_export_allowed"] is not False
        or new["physical_accuracy_verified"] is not False
        or any(new[k] != v for k, v in SETTINGS.items())
        or new["common_window_mev"] != old["common_window_mev"]
        or source["xy_sha256"] != SOURCE_DIGESTS["fine_321"]
        or digest((source["x_mev"], source["y_per_mev"])) != source["xy_sha256"]
        or source["mission_duration_s"] != old["sources"]["fine_321"]["mission_duration_s"]
        or out["unit"] != "cm^-2 MeV^-1"
        or not out["incomplete_reasons"]
        or new["output_centers_mev"] != source["x_mev"]
        or digest(new["output_edges_mev"]) != NEW_EDGES_SHA
    ):
        raise ValueError("Wrong source, output geometry, units, or completion state.")
    d0, d1 = old["diagnostics"], new["diagnostics"]
    # The earlier batch also had two other inputs; the response and its panels
    # must still match for the retained source. Equal counts alone do not suffice.
    for k in (
        "panel_records",
        "response_evaluations",
        "depth_partition_strategy",
        "depth_partition_budget_exceeded",
        "depth_output_crossing_count",
        "omitted_unsupported_intervals",
        "implicit_time_factor_applied",
        "subdivisions",
        "omission_policy",
    ):
        if d0[k] != d1[k]:
            raise ValueError(f"Different incident/depth policies or panels: {k}")
    if (
        d1["response_evaluations"] != 1212
        or d1["response_bin_evaluations"] != 1212 * 321
        or d1["primitive_response_evaluations"] != 1212
        or d1["normative_export_allowed"] is not False
        or d1["source_count"] != 1
    ):
        raise ValueError("Incomplete or unexpected transport.")
    edges = list(map(_number, new["output_edges_mev"]))
    _counts(out, edges, WINDOW)
    return (
        Histogram(
            tuple(map(_number, old["output_edges_mev"])),
            tuple(map(_number, output["ordinate_per_mev"])),
        ),
        Histogram(tuple(edges), tuple(map(_number, out["ordinate_per_mev"]))),
    )


def with_direct(report: dict[str, Any], direct: dict[str, Any]) -> dict[str, Any]:
    """Compare direct whole bands with sums over exact child edges (not reconstructed cells)."""
    k = ("case", "shield_g_cm2", "depth_steps", "survival_steps")
    if (
        direct["schema"] != "radar.gcr-v4-explicit-exit-bands.v1"
        or any(direct[key] != SETTINGS[key] for key in k)
        or direct["source_xy_sha256"] != SOURCE_DIGESTS["fine_321"]
        or direct["incident_nodes_sha256"] != GL4_SHA
        or direct["unit"] != "cm^-2"
        or direct["transport_evaluated"] is not True
        or tuple(map(_number, direct["common_window_mev"])) != WINDOW
        or tuple(map(_number, direct["band_edges_mev"])) != BANDS
        or direct["depth_policy"] != "standard_shared_legacy_frozen_no_additional_crossings"
        or direct["normative_export_allowed"] is not False
        or direct["status"] != "INCOMPLETE"
        or direct["physical_accuracy_verified"] is not False
        or direct["incident_panel_class_counts"]
        != {"evaluate": 303, "omitted_unsupported": 298, "source_zero": 20}
        or any(
            direct["depth_partition_preflight"][layout]
            != {"budget_exceeded": True, "extra_knots": 0}
            for layout in ("standard161", "standard321", "broad", "nested")
        )
        or direct["planned_vector_responses_per_layout"] != 1212
        or any(
            direct["diagnostics"][layout]["vector_responses"] != 1212
            for layout in ("broad", "nested")
        )
    ):
        raise ValueError("Unmatched, incomplete or unqualified direct comparison.")
    edges = tuple(map(_number, direct["split_edges_mev"]))
    if (
        edges[::2] != BANDS
        or len(edges) != 2 * len(BANDS) - 1
        or any(b <= a for a, b in zip(edges, edges[1:]))
    ):
        raise ValueError("Direct band edges are not exactly nested.")
    base = tuple(map(_number, direct["band_counts_cm_minus2"]))
    split = tuple(map(_number, direct["split_counts_cm_minus2"]))
    if len(split) + 1 != len(edges) or len(base) + 1 != len(BANDS):
        raise ValueError("Incomplete direct counts.")
    paired = tuple(a + b for a, b in zip(split[::2], split[1::2], strict=True))
    for pair, stored in zip(paired, direct["split_recombined_counts_cm_minus2"], strict=True):
        if abs(pair - _number(stored)) > D("1e-14") * pair:
            raise ValueError("Wrong pairing of sub-band counts.")

    def against(row: dict[str, Any], broad: D, nested: D) -> dict[str, Any]:
        return {
            **row,
            "direct_parent": float(broad),
            "direct_children_sum": float(nested),
            "direct_children_change_relative_to_parent": _relative(nested - broad, broad),
            "coarse_hist_change_relative_to_direct_children": _relative(
                _number(row["coarse"][1]) - nested, nested
            ),
            "fine_hist_change_relative_to_direct_children": _relative(
                _number(row["fine"][1]) - nested, nested
            ),
        }

    return {
        **report,
        "window": against(report["window"], sum(base, D(0)), sum(paired, D(0))),
        "bands": [against(r, a, b) for r, a, b in zip(report["bands"], base, paired, strict=True)],
    }


def compare(
    old: dict[str, Any], new: dict[str, Any], direct: dict[str, Any] | None = None
) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 60
        a, b = _pair(old, new)
        rows = [compare_band(a, b, lo, hi) for lo, hi in zip(BANDS, BANDS[1:])]
        report = {
            "schema": "radar.gcr-v4-secondary-exit-comparison.v1",
            "case": SETTINGS,
            "source_nodes": 321,
            "exit_bins": [len(a.density), len(b.density)],
            "common_native_edges": len(set(a.edges) & set(b.edges)),
            "count_units": "cm^-2",
            "mass_order": ["whole_bins_only", "histogram_estimate", "all_intersecting_bins"],
            "window": compare_band(a, b, *WINDOW),
            "bands": rows,
            "status": "INCOMPLETE",
            "normative_export_allowed": False,
            "includes_unknown_nuclear_yield": False,
        }
        return report if direct is None else with_direct(report, direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument(
        "--direct", type=Path, help="Optional explicitly integrated nested-band result"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    old, old_sha = read_witness(args.coarse)
    new, new_sha = read_witness(args.fine)
    additional, direct_sha = read_witness(args.direct) if args.direct else (None, None)
    report = compare(old, new, additional)
    report["input_file_sha256"] = {"161": old_sha, "321": new_sha, "direct": direct_sha}
    if args.output is not None:
        write_new_json_report(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))
