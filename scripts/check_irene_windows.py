"""Offline IRENE Mean: compare the initial track with disjoint orbits across five years.

This is a sensitivity test, not a reconstruction of the intervening time series.
Run from the checkout with python -m scripts.check_irene_windows --output ... .
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar.core.profiles import IRENE_DOCUMENT
from radar.core.project import OrbitConfig
from radar.core.types import Particle, RadiationProductKind, SpectrumCompleteness, SpectrumQuantity
from radar.core.units import Unit
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene import (
    AE9_KNOTS_MEV,
    AE9_MEV,
    AP9_KNOTS_MEV,
    AP9_MEV,
    IreneErbModel,
    _PEAK_SUBDIVISIONS,
    _peak_positions,
    _peak_ticks,
    _period,
    _transport_parameter,
    irene_steps,
    irene_trajectory,
)
from radar.erb.irene_cli import run_irene
from radar.erb.irene_io import IRENE_VERSION
from radar.erb.irene_mission import SEED as TURN_SEED, cell_widths, mission_blocks, turn_design
from radar.erb.model import _erb_spectrum
from radar.erb.shielding import (
    calculate_erb_electron_shielding_spectrum,
    calculate_erb_proton_shielding_spectrum,
)
from radar.erb.trajectory import TRACK_ORBITS
from radar.shielding.resources import load_normative_shielding_tables
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS

EPOCH_MJD = 61041.0  # 2026-01-01 UTC
MISSION_SECONDS = 5 * ERB_SECONDS_PER_YEAR
SEED = 20261213
KNOTS = {"AP9": AP9_KNOTS_MEV, "AE9": AE9_KNOTS_MEV}
GRIDS = {"AP9": AP9_MEV, "AE9": AE9_MEV}
BANDS = {"AP9": (0.2, 300.0), "AE9": (0.16, 6.5)}
Array = NDArray[np.float64]
Rows = dict[str, Array]
Record = dict[str, Any]


def distributed_turns(complete: int) -> tuple[int, ...]:
    """Two interleaved cohorts, each spanning all mission deciles. Zero based."""
    count = 2 * TRACK_ORBITS
    if complete // count <= TRACK_ORBITS:
        raise ValueError("Too few complete revolutions to exclude the initial track.")
    rng = np.random.Generator(np.random.PCG64(SEED))
    turns = [
        int(rng.integers(i * complete // count, (i + 1) * complete // count)) for i in range(count)
    ]
    if turns[0] < TRACK_ORBITS:
        turns[0] = int(rng.integers(TRACK_ORBITS, complete // count))
    return tuple(turns)


def midpoints(orbit: OrbitConfig, steps: int, turns: tuple[int, ...]) -> Array:
    """Advance the orbit, Earth rotation and absolute MJD together, including gaps."""
    cells = np.asarray(turns, dtype=np.int64)[:, None] * steps + np.arange(steps)
    ticks = cells.ravel() * _PEAK_SUBDIVISIONS + _PEAK_SUBDIVISIONS // 2
    return _peak_positions(orbit, steps, EPOCH_MJD, ticks)


def fetch(positions: Array) -> Rows:
    # Bound CLI memory and output size. Never integrate over a time gap between turns.
    blocks: list[Rows] = []
    for start in range(0, len(positions), 10_000):
        p, e = run_irene(positions[start : start + 10_000], AP9_KNOTS_MEV, AE9_KNOTS_MEV)
        blocks.append({"AP9": p.flux, "AE9": e.flux})
    return {s: np.vstack([b[s] for b in blocks]) for s in KNOTS}


def fixed_geo(positions: Array) -> Rows:
    """Control only: same nominal GEO radius and dates, no terrestrial longitude drift."""
    fixed = positions.copy()
    fixed[:, 1] = np.linalg.norm(positions[0, 1:])
    fixed[:, 2:] = 0.0
    return fetch(fixed)


def interpolate(rows: Rows, size: int) -> Rows:
    # Pointwise interpolation and max do not commute.
    out = {}
    for s, knots in KNOTS.items():
        a = rows[s]
        if a.shape != (size, len(knots)) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"{s}: invalid IRENE timeline")
        out[s] = np.array([np.interp(GRIDS[s], knots, row) for row in a])
    return out


def band_integral(rows: Array, species: str) -> Array:
    """Trapezoids on the actual energy grid, with all database knots and band edges."""
    x = np.asarray(GRIDS[species])
    lo, hi = BANDS[species]
    sel = (x >= lo) & (x <= hi)
    y = rows[..., sel]
    return np.asarray(np.sum(0.5 * (y[..., 1:] + y[..., :-1]) * np.diff(x[sel]), axis=-1))


def window(
    orbit: OrbitConfig,
    steps: int,
    turns: tuple[int, ...],
    rows: Rows,
    query: Callable[[Array], Rows],
) -> Record:
    size = len(turns) * steps
    y = interpolate(rows, size)
    # First ten are continuous. Never attach unrelated endpoints in the other cohorts.
    starts = (0,) if turns == tuple(range(TRACK_ORBITS)) else tuple(t * steps for t in turns)
    ticks = np.union1d(*[_peak_ticks(v, block_starts=starts) for v in y.values()])
    extra = {}
    if ticks.size:
        p = _peak_positions(orbit, steps, EPOCH_MJD, ticks)
        extra = interpolate(query(p), len(p))
    result: Record = {"turns": turns, "base_count": size, "peak_extra_count": len(ticks)}
    for s, base in y.items():
        # Refinement is deliberately absent from the temporal mean.
        avg = base.mean(axis=0)
        all_points = np.vstack((base, extra[s])) if extra else base
        envelope = all_points.max(axis=0)
        by_turn = band_integral(base, s).reshape(-1, steps).mean(axis=1)
        result[s] = {
            "mean": avg.tolist(),
            "envelope": envelope.tolist(),
            "orbit_means": by_turn.tolist(),
            "band_mean": float(band_integral(avg, s)),
            "band_envelope": float(band_integral(envelope, s)),
            "max_simultaneous_band": float(band_integral(all_points, s).max()),
        }
    return result


def change(a: float, b: float) -> float | None:
    """Absolute percent difference relative to the second *sample*, not a truth."""
    return 100 * abs(a - b) / b if b else None


def compare(first: Record, a: Record, b: Record, s: str) -> Record:
    differences = {}
    for key in ("band_mean", "band_envelope", "max_simultaneous_band"):
        if key == "band_mean":
            # Equal number of complete equal-duration turns. Peak-only rows have zero weight.
            pooled = (a[key] + b[key]) / 2
        elif key == "band_envelope":
            combined = np.maximum(a["envelope"], b["envelope"])
            pooled = float(band_integral(combined, s))
        else:
            pooled = max(a[key], b[key])
        differences[key] = {
            "pooled": pooled,
            "first_vs_pooled_pct": change(first[key], pooled),
            "first_vs_a_pct": change(first[key], a[key]),
            "first_vs_b_pct": change(first[key], b[key]),
            "a_vs_b_pct": change(a[key], b[key]),
        }
    return differences


def transmitted(s: str, values: Array, peak: bool, thickness: float) -> float:
    """Direct full-grid transfer, not limited to the pre-shielding comparison band."""
    proton = s == "AP9"
    particle = Particle.PROTON if proton else Particle.ELECTRON
    spectrum = _erb_spectrum(
        energies_mev=GRIDS[s],
        values=tuple((values if peak else values * MISSION_SECONDS).tolist()),
        quantity=(
            SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
            if peak
            else SpectrumQuantity.DIFFERENTIAL_FLUENCE
        ),
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        particle=particle,
        model="irene_window_check",
        product_kind=(
            RadiationProductKind.MAXIMUM_FLUX if peak else RadiationProductKind.MISSION_FLUENCE
        ),
        mission_seconds=MISSION_SECONDS,
        version=IreneErbModel.version,
        document_refs=(IRENE_DOCUMENT,),
        dataset_refs=(s + "V15_runtime_tables.mat",),
        transformation_name="irene_orbit_spectrum",
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("IRENE window sensitivity only.",),
        sampling_parameters=(
            ("source_energy_interpolation", "piecewise_linear"),
            _transport_parameter(particle),
        ),
    )
    tables = load_normative_shielding_tables()
    if proton:
        result = calculate_erb_proton_shielding_spectrum(
            spectrum=spectrum, tables=tables, thickness_g_cm2=thickness
        ).total
    else:
        result = calculate_erb_electron_shielding_spectrum(
            spectrum=spectrum, tables=tables, thickness_g_cm2=thickness
        ).primary
    if result.bin_edges is None:
        raise ValueError("Expected bins after positive Al thickness.")
    return float(np.dot(result.y, np.diff(result.bin_edges)))


def shield_check(case: Record, thickness: float) -> Record:
    data: Record = {"al_g_cm2": thickness}
    for s in GRIDS:
        data[s] = {}
        for key, label in (("mean", "fluence_per_cm2"), ("envelope", "envelope_per_cm2_s")):
            peak = key == "envelope"
            first, a, b = (np.asarray(case[g][s][key]) for g in ("initial", "A", "B"))
            pooled = np.maximum(a, b) if peak else (a + b) / 2
            start = transmitted(s, first, peak, thickness)
            control = transmitted(s, pooled, peak, thickness)
            data[s][label] = {
                "initial": start,
                "pooled": control,
                "first_vs_pooled_pct": change(start, control),
            }
    return data


def evaluate(orbit: OrbitConfig, query: Callable[[Array], Rows] = fetch) -> Record:
    steps = irene_steps(orbit)
    period = _period(orbit)
    complete = int(MISSION_SECONDS // period)
    turns = distributed_turns(complete)
    _, initial = irene_trajectory(orbit, steps, EPOCH_MJD)
    first = window(orbit, steps, tuple(range(TRACK_ORBITS)), query(initial), query)
    groups = []
    for offset in (0, 1):
        ids = turns[offset::2]
        p = midpoints(orbit, steps, ids)
        groups.append(window(orbit, steps, ids, query(p), query))
    a, b = groups
    return {
        "period_s": period,
        "steps_per_orbit": steps,
        "complete_turns": complete,
        "initial": first,
        "A": a,
        "B": b,
        "comparison": {s: compare(first[s], a[s], b[s], s) for s in GRIDS},
    }


def turn_ladder(
    orbit: OrbitConfig,
    count: int,
    depths: list[float],
    query: Callable[[Array], Rows] = fetch,
) -> Record:
    """Compare complete turns only, with the same time and energy grid at every size."""
    if count < 16:
        raise ValueError("A ladder needs at least 16 turns.")
    n = int(MISSION_SECONDS // _period(orbit))
    ids, group = turn_design(n, count)
    widths = cell_widths(orbit)
    # Fetch chronologically, use fixed duration weights, restore nested Sobol order.
    chunks: dict[str, list[Array]] = {s: [] for s in KNOTS}
    remaining = count * len(widths)
    for block in mission_blocks(orbit, EPOCH_MJD, MISSION_SECONDS, sample_turns=count):
        points = block.positions[:remaining]
        rows = query(points)
        for s, grid in KNOTS.items():
            y = rows[s]
            if y.shape != (len(points), len(grid)) or not np.isfinite(y).all() or (y < 0).any():
                raise ValueError(f"{s}: invalid IRENE timeline")
            chunks[s].append(y)
        remaining -= len(points)
        if not remaining:
            break
    if remaining:
        raise ValueError("Missing complete turns in IRENE timeline.")
    result: Record = {
        "turns": ids.tolist(),
        "group_b": group.tolist(),
        "cells_per_turn": len(widths),
        "thickness_g_cm2": [0.0, *depths],
        "unit": "cm^-2 s^-1",
    }
    for s, knots in KNOTS.items():
        data = np.vstack(chunks[s]).reshape(count, len(widths), len(knots))
        turns = np.empty((count, len(knots)))
        turns[ids.argsort()] = np.average(data, axis=1, weights=widths)

        def integrals(y: Array) -> list[float]:
            grid = np.interp(GRIDS[s], knots, y.mean(axis=0))
            bare = float(np.dot(0.5 * (grid[1:] + grid[:-1]), np.diff(GRIDS[s])))
            return [bare, *(transmitted(s, grid, False, d) / MISSION_SECONDS for d in depths)]

        stages: list[Record] = []
        for exponent in range(4, count.bit_length()):
            size = 2**exponent
            y, mask = turns[:size], group[:size]
            total, a, b = integrals(y), integrals(y[~mask]), integrals(y[mask])
            stages.append(
                {
                    "count": size,
                    "integrals": total,
                    "a": a,
                    "b": b,
                    "ab_pct": [change(i, j) for i, j in zip(a, b, strict=True)],
                    "doubling_pct": (
                        [change(i, j) for i, j in zip(stages[-1]["integrals"], total, strict=True)]
                        if stages
                        else None
                    ),
                }
            )
        result[s] = stages
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orbit", choices=[x.name for x in STAGE4_REFERENCE_SCENARIOS])
    parser.add_argument("--fixed-geo", action="store_true", help="Hold GEO at longitude 0°")
    parser.add_argument("--turn-ladder", type=int, help="Mean only, 16, 32, ... up to this count")
    parser.add_argument(
        "--al-g-cm2",
        type=float,
        nargs="+",
        choices=(0.01, 0.1, 1, 3, 10),
        help="Also run direct transfer (slow) over the full energy grids",
    )
    args = parser.parse_args()
    if args.fixed_geo and args.orbit != "GEO":
        parser.error("--fixed-geo requires --orbit GEO")
    if args.output.exists():
        parser.error("Choose a new report path.")
    if args.turn_ladder is not None:
        if args.fixed_geo:
            parser.error("--turn-ladder uses the nominal trajectory")
        write_new_json_report(
            args.output,
            {
                "irene": IRENE_VERSION,
                "flux": "Mean/1PtDiff",
                "status": "INCOMPLETE",
                "epoch_mjd": EPOCH_MJD,
                "mission_s": MISSION_SECONDS,
                "scope": "complete-turn sensitivity only; final fraction excluded",
                "sobol_seed": TURN_SEED,
                "orbits": {
                    case.name: turn_ladder(case.orbit, args.turn_ladder, args.al_g_cm2 or [])
                    for case in STAGE4_REFERENCE_SCENARIOS
                    if not args.orbit or args.orbit == case.name
                },
            },
        )
        return
    report: Record = {
        "irene": IRENE_VERSION,
        "flux": "Mean/1PtDiff",
        "status": "INCOMPLETE",
        "scope": "sampling sensitivity only; not a full mission or a stochastic extreme",
        "epoch_mjd": EPOCH_MJD,
        "mission_s": MISSION_SECONDS,
        "seed_pcg64": SEED,
        "turn_number_origin": 0,
        "energies_mev": GRIDS,
        "band_mev": BANDS,
        "trajectory": "fixed_geo_0_deg" if args.fixed_geo else "radar_ost_orbit",
        "differential_unit": "cm^-2 s^-1 MeV^-1",
        "band_unit": "cm^-2 s^-1",
        "orbits": {
            case.name: evaluate(case.orbit, fixed_geo if args.fixed_geo else fetch)
            for case in STAGE4_REFERENCE_SCENARIOS
            if not args.orbit or args.orbit == case.name
        },
    }
    if args.al_g_cm2:
        for case in report["orbits"].values():
            case["shielding"] = [shield_check(case, d) for d in args.al_g_cm2]
    write_new_json_report(args.output, report)


if __name__ == "__main__":
    main()
