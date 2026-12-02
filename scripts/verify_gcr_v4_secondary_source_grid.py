"""Reconcile the fixed-output source-grid run with both older LEO pilot spectra.

Offline arithmetic on the saved spectra: no transport, refitting, or physical
reference. Reconstruct the represented counts inside the common exit window
from differential ordinates, independently of the source-grid runner.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from check_gcr_v4_secondary_pilot import CASE, SOURCE_SHA256, compare_witnesses, read_witness

EDGE_SHA256 = "858e8d9342f4f6c03203578a95f856b73820d982563d1016740ce5281ca07c1d"
SETTINGS = dict(
    case=CASE,
    shield_g_cm2=1.0,
    depth_steps=24,
    survival_steps=64,
    depth_policy="shared_legacy",
    incident_panel_subdivisions=1,
)

SOURCE_DIGESTS = {
    "coarse_161": SOURCE_SHA256,
    "fine_321": "914dad1e016532fd7af5c2642d1381ab92676aedf9c485273aca164fcfc7ba8b",
    "coarse_linear_on_321": "d2db002bdc5c4c48cefcd189edafb0cf666773667e49d3356a0a7b883d08522d",
}


def _number(value: object) -> Decimal:
    if type(value) not in (int, float):
        raise ValueError("Expected a nonnegative numerical coordinate, density, or count.")
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError("Invalid physical coordinate, density, or count.")
    return number


def _close(a: Decimal, b: Decimal) -> bool:
    # Relative only: a tiny occupied cell is not interchangeable with zero.
    return abs(a - b) <= Decimal("3e-13") * max(a, b)


def _counts(
    output: dict[str, Any], edges: list[Decimal], window: tuple[Decimal, Decimal]
) -> list[Decimal]:
    result = []
    for y, stored, a, b in zip(
        output["ordinate_per_mev"], output["counts_cm_minus2"], edges[:-1], edges[1:], strict=True
    ):
        span = max(Decimal(0), min(b, window[1]) - max(a, window[0]))
        value = _number(y) * span
        if not _close(value, _number(stored)):
            raise ValueError("Saved bin count disagrees with differential density and window.")
        result.append(value)
    if not _close(sum(result, Decimal(0)), _number(output["integral_cm_minus2"])):
        raise ValueError("Saved window integral disagrees with its differential spectrum.")
    return result


def changes(ref: list[Decimal], candidate: list[Decimal]) -> dict[str, Any]:
    total = sum(ref, Decimal(0))
    if total <= 0:
        raise ValueError("Cannot normalize to an empty reference spectrum.")
    pairs = list(zip(ref, candidate, strict=True))
    local = [(abs(b - a) / a, i) for i, (a, b) in enumerate(pairs) if a > 0]
    worst, index = max(local)
    return {
        "reference_integral": str(total),
        "candidate_integral": str(sum(candidate)),
        "signed_relative": str(sum(b - a for a, b in pairs) / total),
        "normalized_l1": str(sum(abs(b - a) for a, b in pairs) / total),
        "nonzero_reference_bins": len(local),
        "reference_positive_bins_ge_one_percent": sum(d >= Decimal(".01") for d, _ in local),
        "max_relative_to_occupied_reference_bin": str(worst),
        "index_zero_based": index,
        "zero_to_positive": sum(a == 0 < b for a, b in pairs),
        "positive_to_zero": sum(b == 0 < a for a, b in pairs),
    }


def reconcile(
    now: dict[str, Any], previous: tuple[dict[str, Any], dict[str, Any]] | None = None
) -> dict[str, Any]:
    if previous is not None:
        prior, doubled = previous
        compare_witnesses(prior, doubled)  # checks the original scenario, full arrays and units
        if (
            now["output_edges_mev"] != prior["output_edges_mev"]
            or now["common_window_mev"] != prior["common_window_mev"]
        ):
            raise ValueError("The archived and current windows or bin edges differ.")
    diag = now["diagnostics"]
    centers = now["output_centers_mev"]
    if (
        now["schema"] != "radar.gcr-v4-secondary-source-grid.v1"
        or now["status"] != "INCOMPLETE"
        or now["normative_export_allowed"] is not False
        or now["transport_evaluated"] is not True
        or now["physical_accuracy_verified"] is not False
        or any(now[k] != v for k, v in SETTINGS.items())
        or now["common_window_mev"] != [centers[0], centers[-1]]
        or sha256(json.dumps(now["output_edges_mev"], separators=(",", ":")).encode()).hexdigest()
        != EDGE_SHA256
        or (diag["planned_response_evaluations"], diag["response_evaluations"]) != (1212, 1212)
        or diag["source_count"] != 3
        or diag["depth_partition_strategy"] != "shared_legacy"
        or diag["status"] != "INCOMPLETE"
        or diag["normative_export_allowed"] is not False
    ):
        raise ValueError("Not the completed source-grid experiment on the same physical bins.")
    if now["output_centers_mev"] != now["sources"]["coarse_161"]["x_mev"]:
        raise ValueError("Output centres differ from the original pilot.")
    for name, digest in SOURCE_DIGESTS.items():
        source = now["sources"][name]
        actual = sha256(
            json.dumps((source["x_mev"], source["y_per_mev"]), separators=(",", ":")).encode()
        ).hexdigest()
        if actual != digest or source["xy_sha256"] != actual:
            raise ValueError(f"{name}: stored source does not match the fixed experiment.")
        if now["outputs"][name]["unit"] != "cm^-2 MeV^-1":
            raise ValueError("Unexpected differential fluence unit.")
    with localcontext() as ctx:
        ctx.prec = 60
        edges = list(map(_number, now["output_edges_mev"]))
        window = _number(now["common_window_mev"][0]), _number(now["common_window_mev"][1])
        coarse, fine, control = (
            _counts(now["outputs"][key], edges, window)
            for key in ("coarse_161", "fine_321", "coarse_linear_on_321")
        )
        metrics = changes(coarse, fine)
        i = metrics["index_zero_based"]
        metrics["worst_bin_mev"] = [str(edges[i]), str(edges[i + 1])]
        report = {
            "units": "cm^-2",
            "normalization": "reference of each pair",
            "source_161_to_321_common_panels": metrics,
            "redundant_knots_common_panels": changes(coarse, control),
            "normative_export_allowed": False,
        }
        if previous is not None:
            for name, old in zip(("original", "doubled"), previous, strict=True):
                counts = old["panel_bin_counts_in_common_window_cm_minus2"]
                report[f"{name}_panels_to_common_same_source"] = changes(
                    list(map(_number, counts)), coarse
                )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_grid", type=Path)
    parser.add_argument("--prior", nargs=2, type=Path, metavar=("PILOT", "DOUBLED"))
    args = parser.parse_args()
    new, digest = read_witness(args.source_grid)
    hashes = {"source_grid": digest}
    old_pair = None
    if args.prior:
        one, two = (read_witness(p) for p in args.prior)
        old_pair = one[0], two[0]
        hashes.update(original=one[1], doubled=two[1])
    print(json.dumps({**reconcile(new, old_pair), "input_file_sha256": hashes}, indent=2))
