"""Stage 4.4: separate orbit density, duration and initial orientation at fixed sources."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from typing import Any

from radar.core.types import AssessmentMode
from radar.geomagnetic.ost_mission import (
    MISSION_MLT_NODES,
    MISSION_STEPS_PER_ORBIT,
    mission_access,
    mission_grid,
)
from radar.geomagnetic.penetration import PenetrationFunction
from radar.geomagnetic.rigidity import RigidityGrid
from radar.report_io import write_new_json_report
from radar.validation.source_grid_matrix import _assert_roster, _selected, _source_products
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts.audit_irene_full import _channels
from scripts.check_erb_sampling import SCENARIOS, compare
from scripts.validate_heo_orbit_sampling import _finite_trapezoid, _product_key, _source_rigidities

Record = dict[str, Any]
Access = Callable[..., tuple[float, ...]]
WINDOWS = {"16d": 16 * 86400., "mission": 5 * 365.25 * 86400}
PHASES = (0., 90.)
FACTORS: dict[str, Record] = {
    "mlt_density": dict(mlt_sample_count=2 * MISSION_MLT_NODES),
    "kp0": dict(kp=0),
    "kp9": dict(kp=9),
    "quiet": dict(apply_disturbance=False),
    "printed": dict(shadow="printed"),
    "none": dict(shadow="none"),
}


def _digest(obj: object) -> str:
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sources() -> tuple[RigidityGrid, Record, Record]:
    """Keep the original energy nodes, including zero and incomplete source products."""
    items = _selected(_source_products(1))
    _assert_roster(items)
    rigidities = {_product_key(p): _source_rigidities(p) for p in items}
    grid = RigidityGrid(tuple(sorted({r for rr in rigidities.values() for r in rr})))
    index = {r: i for i, r in enumerate(grid.values_gv)}
    data: Record = {}
    summary: Record = {}
    for p in items:
        key, s = _product_key(p), p.spectrum
        peak = s.assessment_mode is AssessmentMode.PEAK
        if (key in data or s.bin_edges is not None or s.completeness is None
                or s.mission_duration_s != (None if peak else WINDOWS["mission"])):
            raise ValueError(f"Unexpected source identity, grid or temporal basis: {key}")
        data[key] = dict(x=s.x, y=s.y, indices=tuple(index[r] for r in rigidities[key]),
                         unit=s.y_unit.value)
        summary[key] = dict(
            status=s.completeness.value, reasons=s.incomplete_reasons, zero=not any(s.y),
            mode="peak" if peak else "cumulative", mission_duration_s=s.mission_duration_s,
            energy_unit=s.x_unit.value, differential_unit=s.y_unit.value,
            integral_unit="cm^-2 s^-1" if peak else "cm^-2", nodes=len(s.x),
            bounds=(s.x[0], s.x[-1]), integral=_finite_trapezoid(s.x, s.y),
            sha256=_digest(asdict(p)),
        )
    return grid, data, summary


def _weighted(sources: Record, grid: RigidityGrid, values: tuple[float, ...]) -> Record:
    psi = PenetrationFunction(grid, values, model="stage4.4").values
    if any(b < a for a, b in zip(psi, psi[1:])):
        raise ValueError("Access must not decrease with rigidity.")
    result = {}
    for key, s in sources.items():
        # Both peak and fluence already carry their own time basis.
        y = tuple(v * psi[i] for v, i in zip(s["y"], s["indices"], strict=True))
        result[key] = dict(x=s["x"], y=y, unit=s["unit"], integral=_finite_trapezoid(s["x"], y))
    return result


def _comparison(
    axis: str, a: Record, b: Record, *, details: bool, sensitivity: bool = False,
) -> Record:
    if not a or a.keys() != b.keys():
        raise ValueError("Expected the same set of source products.")
    rows: Record = {}
    worst_integral = worst_channel = None
    for key, base in a.items():
        ref = b[key]
        delta = compare(base, ref)
        x, y = base["integral"], ref["integral"]
        integral = delta["integral_percent"]
        channel = delta["max_node_percent"]
        row = dict(
            base=x, refined=y, signed_percent=100 * (x - y) / y if y else None,
            integral_percent=integral, integral_zero_transition=delta["integral_zero_transition"],
            joint_zero_nodes=len(delta["both_zero_mev"]),
            nonzero_pairs=len(base["x"]) - len(delta["both_zero_mev"]),
            zero_transitions=len(delta["zero_transitions_mev"]),
            max_node_percent=channel,
            worst_energy=delta["worst_energy_mev"],
        )
        if not sensitivity:
            row["integral_status"] = ("UNSCORED" if x == y == 0 else
                                      "FAILED" if integral is None or integral >= 1 else "PASSED")
            row["failed_nodes"] = delta["failed_nodes"]
            if details and row["failed_nodes"]:
                row["failed_channels"] = _channels(base, ref, delta)
        rows[key] = row
        if integral is not None and (worst_integral is None or integral > worst_integral["percent"]):
            worst_integral = dict(key=key, percent=integral)
        if channel is not None and (worst_channel is None or channel > worst_channel["percent"]):
            worst_channel = dict(key=key, percent=channel, energy=row["worst_energy"])
    result: Record = dict(
        axis=axis, worst_integral=worst_integral, worst_channel=worst_channel, rows=rows,
        unscored_integrals=sum(r["base"] == r["refined"] == 0 for r in rows.values()),
        **{k: sum(row[k] for row in rows.values()) for k in (
            "integral_zero_transition", "joint_zero_nodes", "nonzero_pairs",
            "zero_transitions",
        )},
    )
    if not sensitivity:
        result["failed_integrals"] = sum(r["integral_status"] == "FAILED" for r in rows.values())
        result["failed_nodes"] = sum(r["failed_nodes"] for r in rows.values())
    return result


def _orbit(
    name: str, grid: RigidityGrid, sources: Record, steps: int, access: Access, factors: bool,
) -> Record:
    orbit = SCENARIOS[name].orbit

    def run(window: str, phase: float, density: int, **overrides: Any) -> tuple[Record, Record]:
        opts: Record = dict(duration_s=WINDOWS[window], raan_deg=phase, steps_per_orbit=density,
                            kp=3, mlt_sample_count=MISSION_MLT_NODES, shadow="geometric",
                            apply_disturbance=True)
        opts.update(overrides)
        step, count, last = mission_grid(orbit, WINDOWS[window], density)
        values = access(orbit, grid, **opts)
        return _weighted(sources, grid, values), dict(
            window=window, psi_sha256=_digest(values), step_s=step, cells=count,
            last_cell_s=last, weight_sum_s=(count-1)*step + last, **opts,
        )

    axes = ("window", "phase", "density")
    levels = (tuple(WINDOWS), PHASES, (steps, 2 * steps))
    runs: dict[tuple[str | float, ...], Record] = {}
    settings: dict[tuple[str | float, ...], Record] = {}
    for window, phase, density in product(*levels):
        label = (window, phase, density)
        runs[label], settings[label] = run(window, phase, density)
    comparisons = []
    for i, axis in enumerate(axes):
        for key in runs:
            if key[i] != levels[i][0]:
                continue
            other = (*key[:i], levels[i][1], *key[i + 1:])
            change = _comparison(axis, runs[key], runs[other],
                                 details=axis == "density" and key[0] == "mission")
            comparisons.append(dict(base=settings[key], refined=settings[other], **change))
    result: Record = dict(orbit=asdict(orbit), comparisons=comparisons)
    if factors:
        result["factors"] = []
        reference = ("mission", 0., steps)
        default, config = runs[reference], settings[reference]
        for axis, overrides in FACTORS.items():
            variant, changed = run(*reference, **overrides)
            if axis == "mlt_density":
                pair = _comparison(axis, default, variant, details=True)
                pair.update(kind="convergence", base=config, refined=changed,
                            metric="100*(base-refined)/refined")
            else:
                pair = _comparison(axis, variant, default, details=False, sensitivity=True)
                pair.update(kind="sensitivity", base=changed, refined=config,
                            metric="100*(variant-default)/default; no acceptance threshold")
            result["factors"].append(pair)
    return result


def build_report(
    names: Sequence[str], base_steps: int = MISSION_STEPS_PER_ORBIT, *,
    access: Access = mission_access, factors: bool = False,
) -> Record:
    if (type(base_steps) is not int or base_steps < 4 or not names or len(set(names)) != len(names)
            or not set(names) <= SCENARIOS.keys() or type(factors) is not bool):
        raise ValueError("Expected at least four steps, unique Stage 4 orbits and a bool factors flag.")
    config = build_stage4_reference_config(SCENARIOS[names[0]], AssessmentMode.CUMULATIVE)
    grid, sources, summary = _sources()
    return dict(
        status="INCOMPLETE", normative_export_allowed=False, profile=config.methodology.profile,
        mission=asdict(config.mission), base_steps=base_steps,
        source_products=summary, rigidities=len(grid.values_gv), grid_sha256=_digest(grid.values_gv),
        metric="100*(base-refined)/refined; strict absolute <1% on nonzero reference",
        scope="Fixed external OST sources times mean access, no time scaling, no Al. "
              "Trapezoid on common energy nodes; MLT ensemble, not a reconstruction. "
              "Full-duration density and optional MLT refinement test separate quadratures. "
              "Kp, no disturbance and shadow changes are model sensitivities only.",
        orbits={name: _orbit(name, grid, sources, base_steps, access, factors) for name in names},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbit", choices=SCENARIOS, nargs="+", default=list(SCENARIOS))
    parser.add_argument("--base-steps", type=int, default=MISSION_STEPS_PER_ORBIT)
    parser.add_argument("--factors", action="store_true",
                        help="Also test MLT refinement and Kp, disturbance and shadow sensitivity.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path.")
    report = build_report(args.orbit, args.base_steps, factors=args.factors)
    write_new_json_report(args.output, report)
    for name, result in report["orbits"].items():
        for row in result["comparisons"]:
            if row["axis"] == "density" and row["base"]["window"] == "mission":
                print(name, row["base"]["raan_deg"], "failed integrals:", row["failed_integrals"],
                      "unscored:", row["unscored_integrals"], "failed nodes:", row["failed_nodes"])
