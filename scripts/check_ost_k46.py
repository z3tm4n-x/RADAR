"""Paired, pre-shield K.1-K.3 fluences. Diagnostics only; no fit or adjustment."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import expm1, fsum, isfinite, log
from pathlib import Path
from typing import Any

from radar.core.types import SolarActivityLevel
from radar.report_io import write_new_json_report
from radar.sep.event_count import calculate_sep_expected_events
from radar.sep.model import OstSepModel
from radar.sep.proton_spectrum import (
    SepProtonSpectrumProduct,
    evaluate_sep_proton_spectrum,
    lookup_sep_proton_coefficients_interpolated,
)
from scripts.run_k_sep import PIN, ROOT, ORBITS, load_k
from scripts.run_k_ae8 import MISSION, ORBITS as BELT_ORBITS
from radar.core.project import CalculationConfig, MissionConfig, MethodologyConfig
from radar.core.profiles import MethodologyProfile
from radar.model_registry import source_model_instances_for_pipeline_config

Row = dict[str, Any]


def integral(x: list[float], y: list[float], lo: float, hi: float, *, power: bool = False) -> float:
    """Integrate point data. Between a zero and a positive knot use linear in both trials."""
    if not (
        len(x) >= 2
        and 0 < x[0] <= lo < hi <= x[-1]
        and isfinite(x[-1])
        and len(x) == len(y)
        and all(a < b for a, b in zip(x, x[1:]))
        and all(isfinite(v) and v >= 0 for v in y)
    ):
        raise ValueError("Nonphysical spectrum or request outside published support")
    parts = []
    for a, b, u, v in zip(x, x[1:], y, y[1:]):
        left, right = max(lo, a), min(hi, b)
        if left >= right:
            continue
        if power and min(u, v) > 0:
            s = log(v / u) / log(b / a)
            t = log(right / left)
            area = left * u * (left / a) ** s * (t if s == -1 else expm1((1 + s) * t) / (1 + s))
        else:
            area = (right - left) * (u + ((left - a) + (right - a)) * (v - u) / (2 * (b - a)))
        parts.append(area)
    return fsum(parts)


def bin_integral(b: Row, lo: float, hi: float, phase: str = "") -> float | None:
    grid = b["edges_mev"]
    if not (
        len(grid) >= 2
        and 0 < grid[0] <= lo < hi <= grid[-1]
        and isfinite(grid[-1])
        and all(a < b for a, b in zip(grid, grid[1:]))
    ):
        raise ValueError("Would extrapolate a belt channel")
    state = b[phase] if phase else b
    parts = []
    for i, (lft, rgt, y) in enumerate(zip(grid[:-1], grid[1:], state["fluence"], strict=True)):
        overlap = min(hi, rgt) - max(lo, lft)
        if overlap > 0:
            if i in state["unavailable_bins"]:
                return None
            if not isfinite(y) or y < 0:
                raise ValueError("Invalid channel fluence")
            parts.append(y * overlap)
    return fsum(parts)


def ratio(num: float | None, den: float) -> float | None:
    return num / den if num is not None and den > 0 else None


def shape_error(predicted: list[float], observed: list[float]) -> float:
    """Compare changes from the first point, not the absolute normalization."""
    if not predicted or not observed or min(*predicted, *observed) <= 0:
        raise ValueError("Require strictly positive ratios")
    return max(
        abs((p / predicted[0]) / (o / observed[0]) - 1)
        for p, o in zip(predicted, observed, strict=True)
    )


def belt_bin(b: Row, ir: Row, k: Row, lo: float, hi: float) -> Row:
    ref = integral(k["x"], k["y"], lo, hi, power=True)
    lin = integral(k["x"], k["y"], lo, hi)
    eight = bin_integral(b, lo, hi)
    nine = integral(ir["x"], ir["y"], lo, hi)
    coarse = integral(ir["x"], ir["coarse_y"], lo, hi)
    return dict(
        lo=lo,
        hi=hi,
        k=ref,
        k_linear=lin,
        old=eight,
        new=nine,
        new_coarse=coarse,
        r8=ratio(eight, ref),
        r9=ratio(nine, ref),
        r8_min=ratio(bin_integral(b, lo, hi, "min"), ref),
        r8_max=ratio(bin_integral(b, lo, hi, "max"), ref),
        change9_pct=100 * (nine - coarse) / nine if nine else None,
    )


def belts(eight: Row, nine: Row, k: Row) -> dict[str, Any]:
    if (
        eight["schema"] != "radar.k46.ae8.v1"
        or nine["schema"] != "radar.k46.irene_mean.turn_sample.v1"
        or eight["duration_s"] != 315576000
        or nine["duration_s"] != 315576000
        or eight["mission"] != asdict(MISSION)
        or eight["mission"] != nine["mission"]
        or eight["location"] != "on_orbit"
        or eight["ordinate_basis"] != "bin_average"
        or eight["fluence_unit"] != "cm^-2 MeV^-1"
        or nine["x_unit"] != "MeV"
        or nine["y_unit"] != eight["fluence_unit"]
        or eight["angular_basis"] != "omnidirectional_4pi"
        or nine["angular_basis"] != eight["angular_basis"]
        or nine["sample_turns"] != [32, 64]
    ):
        raise ValueError("Different time, geometry or IRENE sample policy")
    out: dict[str, Any] = {}
    for orbit, expected in BELT_ORBITS.items():
        if eight["cases"][orbit]["orbit"] != asdict(expected) or nine["orbits"][orbit][
            "orbit"
        ] != asdict(expected):
            raise ValueError(f"{orbit}: mismatched Appendix K geometry")
        for s in ("electron", "proton"):
            b = eight["cases"][orbit][s]
            ir = nine["orbits"][orbit]["spectra"][s]
            ref = k[s][orbit]
            edges = b["edges_mev"]
            pairs = (
                [(0.1, 1.0), (1.0, 5.0)]
                if s == "electron"
                else [(0.1, 1.0), (1.0, 10.0), (10.0, 100.0)]
            )
            bins = [belt_bin(b, ir, ref, a, z) for a, z in zip(edges, edges[1:])]
            windows = [belt_bin(b, ir, ref, a, z) for a, z in pairs]
            out[orbit + "_" + s] = dict(
                bins=bins,
                windows=windows,
                coverage=b["joint_time_fraction"],
                irene_full_domain_change_pct=ir["integral_change_pct"],
            )
    return out


def solar_bounds(sep: Row, k: Row) -> Row:
    """Hold geometry fixed. Bound any model with access <=1, regardless of Kp or cutoff."""
    x = tuple(sep["x"])
    if (
        sep["reference"] != PIN
        or sep["q"] != 0.1
        or sep["launch"] != 2026
        or sep["kp"] != 3
        or len(x) != 41
        or x[30] != 1000
        or x[-1] != 10000
        or set(sep["cases"]) != set(ORBITS)
        or sep["years"] != 10
        or sep["unit"] != "cm^-2 MeV^-1"
    ):
        raise ValueError("Unexpected SEP comparison")
    trials = []
    for year in range(2020, 2031):
        for level in SolarActivityLevel:
            cfg = CalculationConfig(
                mission=MissionConfig(year, 10, level, 0.1),
                orbit=ORBITS["GEO"],
                methodology=MethodologyConfig(profile=MethodologyProfile.OST_134_1044_2007),
            )
            src, _, _ = source_model_instances_for_pipeline_config(
                cfg, sep_energy_grid_mev=x, sep_hze_energy_grid_mev_per_nucleon=None
            )
            if not isinstance(src, OstSepModel):
                raise ValueError("Expected OST model")
            n = calculate_sep_expected_events(
                monthly_smoothed_wolf_numbers=src.monthly_smoothed_wolf_numbers,
                policy=src.event_count_policy,
            ).expected_events
            # The second probability is a counterfactual, never a correction to K.3.
            trial: Row = dict(year=year, level=level.value, events=n)
            for q in (0.1, 0.01):
                coeff = lookup_sep_proton_coefficients_interpolated(
                    src._coefficient_records(),
                    model=src.coefficient_model,
                    product=SepProtonSpectrumProduct.FLUENCE,
                    event_count=n,
                    probability=q,
                )
                values = evaluate_sep_proton_spectrum(energy_grid_mev=x, coefficients=coeff)
                if (
                    year == 2026
                    and level == SolarActivityLevel.MEAN
                    and q == 0.1
                    and list(values) != sep["external"]
                ):
                    raise ValueError("Different source grid or convention")
                trial[str(q)] = values
            trials.append(trial)
    bounds = {
        str(q): [max(t[str(q)][i] for t in trials) for i in range(len(x))] for q in (0.1, 0.01)
    }
    rows = {}
    for orbit, ref in k["sep"].items():
        if tuple(ref["x"]) != x:
            raise ValueError("Mismatched SEP nodes")
        obs = sep["cases"][orbit]
        for f, ext, a in zip(obs["y"], sep["external"], obs["access"], strict=True):
            if not (0 <= f <= ext and ext > 0 and f / ext == a):
                raise ValueError("Inconsistent SEP transmission")
        # A filter may not create protons. 1% guard is larger than tabulation rounding;
        # report also exact values, this is NOT the convergence acceptance test.
        exceed = [e for e, a, b in zip(x, ref["y"], bounds["0.1"], strict=True) if a > 1.01 * b]
        rows[orbit] = dict(abovemax_mev=exceed, orbit=sep["cases"][orbit], k=ref["y"])
    high = range(30, 41)
    base = next(
        j
        for j, t in enumerate(trials)
        if t["year"] == sep["launch"] and t["level"] == SolarActivityLevel.MEAN.value
    )
    curves = {}
    for orbit in ("HEO", "HEO45", "HEO90"):
        a = sep["cases"][orbit]["access"]
        b = sep["cases"]["GEO"]["access"]
        observed = [k["sep"][orbit]["y"][i] / k["sep"]["GEO"]["y"][i] for i in high]
        same = [a[i] / b[i] for i in high]
        alt = [[same[j] * t["0.01"][i] / t["0.1"][i] for j, i in enumerate(high)] for t in trials]
        curves[orbit] = dict(
            energy_mev=x[30:],
            k_ratio=observed,
            same_q=same,
            same_q_shape_error=shape_error(same, observed),
            counterfactual_shape_error_2026_mean=shape_error(alt[base], observed),
            counterfactual_2026_mean=alt[base],
            counterfactual_max_abs_relative_2026_mean=max(
                abs(a / o - 1) for a, o in zip(alt[base], observed, strict=True)
            ),
            counterfactual_min=list(map(min, zip(*alt))),
            counterfactual_max=list(map(max, zip(*alt))),
        )
    return dict(
        expected_events=sep["expected_events"],
        x=x,
        external=sep["external"],
        trials=trials,
        upper=bounds,
        rows=rows,
        elliptic_to_geo=curves,
    )


def build() -> Row:
    k = load_k()
    inputs = {name: (ROOT / f"k46_{name}.json").read_bytes() for name in ("ae8", "irene", "sep")}
    return dict(
        status="INCOMPLETE",
        normative_export_allowed=False,
        reference=PIN,
        model_reports={key: sha256(data).hexdigest() for key, data in inputs.items()},
        belts=belts(json.loads(inputs["ae8"]), json.loads(inputs["irene"]), k),
        solar=solar_bounds(json.loads(inputs["sep"]), k),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    opt = cli.parse_args()
    report = build()
    write_new_json_report(opt.output, report)
    for name, row in report["belts"].items():
        print(name, [(w["lo"], w["hi"], w["r8"], w["r9"]) for w in row["windows"]])
    for name, row in report["solar"]["rows"].items():
        print(name, "above source:", len(row["abovemax_mev"]))
