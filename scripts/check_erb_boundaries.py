"""Paired OST E.3 support audit on the v3 grid and E.1 midpoint tracks.

Run with python -m scripts.check_erb_boundaries. No diagnostic result is
substituted into a production calculation. Missing samples have no estimate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import ceil, isfinite
from pathlib import Path
from typing import Iterable

import numpy as np

from radar.core.types import AssessmentMode
from radar.core.units import Unit
from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM, ERB_SECONDS_PER_YEAR
from radar.erb.field import ost_l_shell_b_over_b0_for_orbit
from radar.erb.model import ErbModelInput, OstErbModel, _ost_erb_solar_max_fraction
from radar.erb.ost_tables import OstErbInterpolationMode
from radar.erb.trajectory import sample_erb_trajectory
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts.check_erb_sampling import GRIDS, SCENARIOS, Record, compare

Point = tuple[float, float] | None
Job = tuple[str, int, int, int | None]


def _spectrum(x: tuple[float, ...], y: np.ndarray, unit: Unit) -> Record:
    values = y.tolist()
    integral = sum((b - a) * (u + v) / 2 for a, b, u, v in zip(
        x[:-1], x[1:], values[:-1], values[1:], strict=True,
    ))
    return {"x": x, "y": values, "unit": unit.value, "integral": integral}


def audit_points(
    points: Iterable[Point], model: OstErbModel, *, fraction_max: float, seconds: float,
) -> Record:
    """Compare v3 and supported contributions at identical, equally weighted points."""
    if (model.interpolation is not OstErbInterpolationMode.STRICT or model.peak_state != "worst"
            or model.refinement is not None):
        raise ValueError("This audit requires uniform STRICT v3 sampling and worst peaks.")
    positions = tuple(points)
    if (not positions or not 0 <= fraction_max <= 1 or not isfinite(seconds) or seconds <= 0
            or any(p is not None and not all(map(isfinite, p)) for p in positions)):
        raise ValueError("Invalid ERB sample set, duration or solar fraction.")
    tables = model._tables()
    results: Record = {"v3": {}, "supported": {}}
    counts = {}
    invalid = positions.count(None)
    for particle, low, high, peak_state in (
        ("proton", tables.proton_min, tables.proton_max, 0),
        ("electron", tables.electron_min, tables.electron_max, 1),
    ):
        x = low.energies_mev
        if x != high.energies_mev:
            raise ValueError("Incompatible solar-state energy grids.")
        # Separate masks retain known zeros and distinguish unavailable peaks.
        flux = np.zeros((2, 2, len(positions), len(x)))
        known = np.zeros((2, 2, len(positions)), dtype=bool)
        for state, table in enumerate((low, high)):
            below = above = no_stencil = alternate = exact = 0
            for i, point in enumerate(positions):
                if point is None:
                    continue
                shell, b = point
                flux[0, state, i] = table.vector(l_shell=shell, b_over_b0=b)
                known[0, state, i] = True
                indices = table.bounded_shell_indices(l_shell=shell, b_over_b0=b)
                if not indices:
                    if shell < table.shells[0].l_shell:
                        below += 1
                    elif shell > table.shells[-1].l_shell:
                        above += 1
                    else:
                        no_stencil += 1
                    continue
                if len(indices) == 1:
                    exact += 1
                elif indices != table.interpolation_support(
                    l_shell=shell, b_over_b0=b,
                ).selected_shell_indices:
                    alternate += 1
                value = table.bounded_vector(l_shell=shell, b_over_b0=b)
                if value is None:
                    raise ValueError("Inconsistent bounded interpolation support.")
                flux[1, state, i] = value
                known[1, state, i] = True
            counts[table.name] = {
                "below_l": below, "above_l": above, "no_local_stencil": no_stencil,
                "alternate": alternate, "exact_l": exact, "used": int(known[1, state].sum()),
            }

        for j, key in enumerate(("v3", "supported")):
            peaks = flux[j, peak_state, known[j, peak_state]]
            results[key][particle + " maximum_flux"] = (
                _spectrum(x, peaks.max(axis=0), Unit.DIFFERENTIAL_FLUX) if len(peaks) else None
            )
            # E.5 is linear. Sum only known contributions of each solar state.
            # E.3 denominator includes the full duration, even for failed traces.
            weighted = [(w, flux[j, k, known[j, k]]) for k, w in
                        enumerate((1 - fraction_max, fraction_max)) if w > 0 and known[j, k].any()]
            results[key][particle + " mission_fluence"] = (
                _spectrum(x, sum(w * rows.sum(axis=0) for w, rows in weighted)
                          * (seconds / len(positions)), Unit.DIFFERENTIAL_FLUENCE)
                if weighted else None
            )
    return {"samples": len(positions), "invalid": invalid, "coverage": counts,
            "all_tables_supported": all(row["used"] == len(positions) for row in counts.values()),
            **results,
            "sensitivity_vs_v3": _differences(results["supported"], results["v3"])}


def _differences(left: Record, right: Record) -> Record:
    # Matching partial sums can conceal different sets of missing points.
    # Retain numerical differences but do not give them a convergence verdict.
    differences: Record = {}
    for key in right:
        if left[key] is None or right[key] is None:
            differences[key] = None
            continue
        delta = compare(left[key], right[key])
        del delta["below_one_percent"]
        differences[key] = delta
    return differences


def _run(job: Job) -> tuple[str, str, Record]:
    name, n, turns, longitude = job
    config = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.CUMULATIVE)
    activity = build_calculation_solar_activity(config)
    fraction = _ost_erb_solar_max_fraction(
        mission=config.mission, reference_start_year=activity.reference_start_year,
        solar_activity=activity,
    )
    model = OstErbModel(anomaly_samples=n, node_samples=turns) if longitude is None else OstErbModel()
    if longitude is None:
        key = "grid"
        fields = model._field_line_samples(ErbModelInput(config, activity))
    else:
        key = f"track_{n}_{longitude}"
        orbit = sample_erb_trajectory(
            config.orbit, steps_per_orbit=n, orbits=turns, initial_longitude_deg=longitude,
        )
        fields = ost_l_shell_b_over_b0_for_orbit(orbit, model._igrf_coefficients())
    if len(fields) != n * turns:
        raise ValueError("Unexpected orbit sample count.")
    report = audit_points(
        ((p.l_shell, p.b_over_b0) if p.valid else None for p in fields), model,
        fraction_max=fraction, seconds=config.mission.lifetime_years * ERB_SECONDS_PER_YEAR,
    )
    report["tracing_warnings"] = sum(bool(p.incomplete_reasons) for p in fields)
    report["fraction_max"] = fraction
    return name, key, report


def _steps(name: str) -> int:
    # E.1 does not specify which altitude to use for HEO. Use a as the
    # representative radius, round upward and repeat at twice the resolution.
    orbit = SCENARIOS[name].orbit
    radius = EARTH_REFERENCE_RADIUS_KM
    altitude = (orbit.apogee_altitude_km + orbit.perigee_altitude_km) / 2
    return ceil(100 * (radius + altitude) / (radius + 1000))


def _case(name: str, runs: Record) -> Record:
    config = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.CUMULATIVE)
    n = _steps(name)
    coarse, fine = f"track_{n}_0", f"track_{2 * n}_0"
    pairs = [("grid", fine), (coarse, fine)]
    pairs.extend((f"track_{n}_{angle}", coarse) for angle in (90, 180, 270))
    return {
        "orbit": asdict(config.orbit), "mission": asdict(config.mission),
        "steps_per_orbit": n, "runs": runs,
        "comparisons": {
            f"{left}_vs_{right}": {
                policy: _differences(runs[left][policy], runs[right][policy])
                for policy in ("v3", "supported")
            } for left, right in pairs
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbit", choices=SCENARIOS)
    parser.add_argument("--grid", type=int, choices=dict(GRIDS), default=48)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.workers < 1:
        parser.error("Provide a new output and positive worker count.")
    names = [args.orbit] if args.orbit else list(SCENARIOS)
    runs: dict[str, Record] = {name: {} for name in names}
    jobs: list[Job] = [(name, args.grid, dict(GRIDS)[args.grid], None) for name in names]
    for name in names:
        n = _steps(name)
        jobs.extend((name, n, 10, angle) for angle in (0, 90, 180, 270))
        jobs.append((name, 2 * n, 10, 0))

    if args.workers == 1:
        for name, key, report in map(_run, jobs):
            runs[name][key] = report
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name, key, report in pool.map(_run, jobs):
                runs[name][key] = report
    write_new_json_report(args.output, {
        "schema": "radar.stage4.erb_boundaries.v1", "status": "INCOMPLETE",
        "normative_export_allowed": False, "version": OstErbModel().version,
        "grid": [args.grid, dict(GRIDS)[args.grid]],
        "track": "10 revolutions; equal-time midpoints; steps and initial node offset in degrees",
        "metric": "absolute percent relative to second; null for absent support or undefined ratio",
        "supported": "partial contributions over full duration, not a corrected complete spectrum",
        "cases": {name: _case(name, runs[name]) for name in names},
    })


if __name__ == "__main__":
    main()
