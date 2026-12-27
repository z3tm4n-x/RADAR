"""Offline IRENE scenarios, separate from the historical ten-turn Mean profile."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date
import hashlib
from math import ceil, floor
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import qmc  # type: ignore[import-untyped]

from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import CalculationConfig, OrbitConfig
from radar.core.types import AssessmentMode
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene import (
    AE9_KNOTS_MEV,
    AP9_KNOTS_MEV,
    _period,
    _positions_at_seconds,
    irene_steps,
)
from radar.erb.irene_cli import run_irene, run_irene_batch, worker_count
from radar.erb.irene_io import IRENE_VERSION, IreneSamples, IreneScenario
from radar.erb.irene_shielding import KNOTS as KNOTS, ScenarioShields
from radar.geomagnetic.ost import EARTH_RADIUS_KM

Array = NDArray[np.float64]
SEED = 20261220


def turn_design(complete: int, count: int) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Nested stratified draw; second Sobol coordinate splits each prefix into A/B."""
    if type(count) is not int or count < 2 or count > complete or count & (count - 1):
        raise ValueError("Choose a power of two from 2 through the number of complete orbits.")
    u = qmc.Sobol(2, seed=SEED).random_base2(count.bit_length() - 1)
    turns = (u[:, 0] * complete).astype(np.int64)
    if np.unique(turns).size != count:
        raise ValueError("Duplicate orbit in this draw; reduce sample size or use full coverage.")
    return turns, u[:, 1] >= 0.5


def cell_widths(orbit: OrbitConfig) -> NDArray[np.int64]:
    """Group odd numbers of dense cells so that each midpoint can be replayed.

    Radius-dependent step recommendations, in seconds. Low nonpolar orbits
    follow the 60 s note on p. 40 of the 1.58.001 manual. Limit the step by
    the most restrictive radius represented inside the proposed interval.
    """
    rp = 1.0 + orbit.perigee_altitude_km / EARTH_RADIUS_KM
    max_step = 10.0 if rp <= 1.3 else 60.0 if rp <= 2 else 300.0 if rp <= 4 else 900.0
    period = _period(orbit)
    n = max(irene_steps(orbit), ceil(period / max_step))
    dt = period / n
    xyz = _positions_at_seconds(orbit, 0.0, (np.arange(n) + 0.5) * dt)
    radius = np.linalg.norm(xyz[:, 1:], axis=1) / EARTH_RADIUS_KM
    limits = np.select(
        [radius <= 1.3, radius <= 2, radius <= 4], [10.0, 60.0, 300.0], default=900.0
    )
    if radius.max() <= 1.3 and not 60 <= orbit.inclination_deg <= 120:
        limits[:] = 60.0
    if (
        orbit.apogee_altitude_km == orbit.perigee_altitude_km == 35786
        and orbit.inclination_deg == 0
    ):
        limits[:] = 3600.0
    widths = []
    i = 0
    while i < n:
        width = min(int(limits[i] / dt), n - i)
        if width % 2 == 0:
            width -= 1
        while width > 0 and np.min(limits[i : i + width]) < width * dt:
            width -= 2
        if width < 1:
            raise ValueError("Base orbit grid cannot meet the IRENE time limits.")
        widths.append(width)
        i += width
    return np.asarray(widths, dtype=np.int64)


@dataclass(frozen=True)
class MissionBlock:
    positions: Array
    seconds: Array


def bisect_mission_block(orbit: OrbitConfig, epoch_mjd: float, block: MissionBlock) -> MissionBlock:
    """Two fresh midpoints per time cell, including the clipped final cell.

    Use the original MJD midpoint as in the paired Step 4.3 calculation.
    This is only for full trajectories, not weighted subsamples of turns.
    """
    mid = (block.positions[:, 0] - epoch_mjd) * 86400
    half = block.seconds / 2
    times = np.column_stack((mid - half / 2, mid + half / 2)).ravel()
    return MissionBlock(_positions_at_seconds(orbit, epoch_mjd, times), np.repeat(half, 2))


def mission_blocks(
    orbit: OrbitConfig,
    epoch_mjd: float,
    duration_s: float,
    *,
    sample_turns: int | None = None,
    block_rows: int = 10000,
) -> Iterator[MissionBlock]:
    """Absolute UTC/GEO rows plus quadrature weights, with no extrapolation across gaps.

    A sample represents complete turns only. Always integrate the final
    fractional orbit directly and clip its last midpoint to the actual cell.
    """
    if not np.isfinite(duration_s) or duration_s <= 0 or not np.isfinite(epoch_mjd):
        raise ValueError("Invalid mission time.")
    if type(block_rows) is not int or not 1 <= block_rows <= 400000:
        raise ValueError("Invalid mission block size.")
    widths = cell_widths(orbit)
    period = _period(orbit)
    dt = period / int(widths.sum())
    complete = floor(duration_s / period)
    tail = duration_s > complete * period
    if sample_turns is None:
        turns = np.arange(complete + int(tail), dtype=np.int64)
        weight = 1.0
    else:
        turns = np.sort(turn_design(complete, sample_turns)[0])
        if tail:
            turns = np.append(turns, complete)
        weight = complete / sample_turns

    starts = np.cumsum(widths) - widths
    chunk = max(1, block_rows // len(widths))
    for j in range(0, len(turns), chunk):
        selected = turns[j : j + chunk]
        left = (selected[:, None] * widths.sum() + starts).ravel() * dt
        spans = np.tile(widths, len(selected)) * dt
        right = np.minimum(left + spans, duration_s)
        valid = left < duration_s
        times = ((left + right) / 2)[valid]
        # Nominal widths avoid cancellation when the epoch is years from zero.
        seconds = np.minimum(spans, duration_s - left)
        seconds *= np.repeat(np.where(selected == complete, 1.0, weight), len(widths))
        seconds = seconds[valid]
        for i in range(0, len(times), block_rows):
            rows = slice(i, i + block_rows)
            yield MissionBlock(_positions_at_seconds(orbit, epoch_mjd, times[rows]), seconds[rows])


class _Member:
    """Streaming accumulators for a single realisation, including all time blocks."""

    def __init__(self, number: int):
        self.number = number
        self.values = {s: np.zeros(len(x)) for s, x in KNOTS.items()}
        self.simultaneous: dict[str, Any] = {}
        self.diagnostics: dict[str, dict[str, int]] = {s: {} for s in KNOTS}
        self.checksums = {s: hashlib.sha256() for s in KNOTS}

    def observe(
        self,
        block: MissionBlock,
        pair: tuple[IreneSamples, IreneSamples],
        peak: bool,
        shields: ScenarioShields | None,
    ) -> None:
        p = block.positions
        for (s, x), result in zip(KNOTS.items(), pair, strict=True):
            for key, cnt in result.diagnostics().items():
                self.diagnostics[s][key] = self.diagnostics[s].get(key, 0) + cnt
            self.checksums[s].update(bytes.fromhex(result.flux_sha256))
            y = result.flux
            if peak:
                if shields is not None:
                    shields.observe(s, y, p, self.number)
                self.values[s] = np.maximum(self.values[s], y.max(0))
                # Integral of one simultaneous row, not integral of the envelope.
                band = (0.5 * (y[:, 1:] + y[:, :-1])) @ np.diff(x)
                i = int(np.argmax(band))
                if s not in self.simultaneous or band[i] > self.simultaneous[s]["flux_per_cm2_s"]:
                    self.simultaneous[s] = {
                        "mjd": float(p[i, 0]),
                        "geo_km": p[i, 1:].tolist(),
                        "flux_per_cm2_s": float(band[i]),
                        "spectrum": y[i].tolist(),
                    }
            else:
                self.values[s] += block.seconds @ y


def _mission_reports(
    config: CalculationConfig,
    first: int,
    last_id: int,
    *,
    sample_turns: int | None,
    include_shielding: bool,
    workers: int | None,
    control_turns: int | None = None,
) -> Iterator[dict[str, Any]]:
    """One trajectory and epoch shared by the standalone and ensemble paths."""
    if config.methodology.profile is not DEFAULT_ENGINEERING_PROFILE:
        raise ValueError("IRENE requires the engineering profile.")
    limit = worker_count(workers)
    epoch = float((date(config.mission.launch_year, 1, 1) - date(1858, 11, 17)).days)
    duration = config.mission.lifetime_years * ERB_SECONDS_PER_YEAR
    peak = config.assessment_mode is AssessmentMode.PEAK
    if control_turns is not None:
        # A diagnostic window is contiguous and unweighted. It is never a
        # subsample used to estimate a mission maximum or a lifetime fluence.
        period = _period(config.orbit)
        if (
            type(control_turns) is not int
            or not 1 <= control_turns <= floor(duration / period)
            or sample_turns is not None
        ):
            raise ValueError("Choose complete control turns within the mission, without sampling.")
        duration = control_turns * period
    if peak and sample_turns is not None:
        raise ValueError("MonteCarlo requires complete mission coverage.")
    scenario = (
        IreneScenario("MonteCarlo", first, epoch) if peak else IreneScenario("Perturbed", first)
    )
    # Spawn only when shielding submits independent work. All flux updates
    # and reductions run on the caller in the original chronological order.
    with ExitStack() as stack:
        pool = None
        if limit > 1 and include_shielding:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=limit))
        shields = (
            ScenarioShields(
                config.shielding.thicknesses_g_cm2,
                peak=peak,
                seconds=duration,
                ensemble=first != last_id,
                pool=pool,
            )
            if include_shielding
            else None
        )
        states = [_Member(n) for n in range(first, last_id + 1)]
        count = 0
        elapsed = 0.0
        last = -np.inf
        for block in mission_blocks(config.orbit, epoch, duration, sample_turns=sample_turns):
            p = block.positions
            if p[0, 0] <= last or (block.seconds <= 0).any():
                raise ValueError("Invalid mission time ordering or weight.")
            last = float(p[-1, 0])
            count += len(p)
            elapsed += float(block.seconds.sum())
            if first == last_id:
                pair = run_irene(p, AP9_KNOTS_MEV, AE9_KNOTS_MEV, scenario=scenario, workers=limit)
                states[0].observe(block, pair, peak, shields)
            else:
                samples = run_irene_batch(
                    p, AP9_KNOTS_MEV, AE9_KNOTS_MEV, start=scenario, last=last_id, workers=limit
                )
                for state, (number, proton, electron) in zip(states, samples, strict=True):
                    if state.number != number:
                        raise ValueError("Missing or out-of-order IRENE scenario.")
                    state.observe(block, (proton, electron), peak, shields)
        if not np.isclose(elapsed, duration, atol=1e-6, rtol=1e-12):
            raise ValueError("IRENE mission weights do not cover the requested lifetime.")
        orbit = config.orbit
        common: dict[str, Any] = {
            "status": "INCOMPLETE",
            "scope": "ERB only, before shielding; one scenario, not a confidence level",
            "version": IRENE_VERSION,
            "mode": scenario.mode,
            "epoch_mjd": epoch,
            "duration_s": duration,
            "samples": count,
            "orbit": {
                "apogee_km": orbit.apogee_altitude_km,
                "perigee_km": orbit.perigee_altitude_km,
                "inclination_deg": orbit.inclination_deg,
                "argument_of_perigee_deg": orbit.argument_of_perigee_deg,
            },
            "time_sampling": "all_cells" if sample_turns is None else "stratified_turn_estimate",
            "cells_per_turn": len(cell_widths(orbit)),
            "complete_turns": floor(duration / _period(orbit)),
            "quadrature_weight_sum_s": elapsed,
            "convergence": "not_certified",
            "energies_mev": KNOTS,
        }
        if sample_turns is not None:
            common["sobol_seed"] = SEED
            common["sampled_turns_zero_based"] = turn_design(
                floor(duration / _period(orbit)), sample_turns
            )[0].tolist()
        if control_turns is not None:
            common["time_sampling"] = "initial_control_window"
            common["complete_turns"] = control_turns
            common["project_lifetime_years"] = config.mission.lifetime_years
        for state in states:
            report: dict[str, Any] = {
                **common,
                "scenario": state.number,
                "diagnostics": state.diagnostics,
                "sha256_of_flux_file_digests": {
                    s: h.hexdigest() for s, h in state.checksums.items()
                },
            }
            spectra = {s: y.tolist() for s, y in state.values.items()}
            if peak:
                report["envelope_per_cm2_s_mev"] = spectra
                report["max_simultaneous_full_band"] = state.simultaneous
            else:
                report["fluence_per_cm2_mev"] = spectra
            if shields is not None:
                report["scope"] = (
                    "ERB only, incident and behind aluminium; one scenario, not a confidence level"
                )
                report["shielding"] = shields.report(state.values, state.number)
            yield report


def scenario_report(
    config: CalculationConfig,
    number: int,
    *,
    sample_turns: int | None = None,
    include_shielding: bool = True,
    workers: int | None = 1,
) -> dict[str, Any]:
    """One traceable realisation. Library callers opt into process spawning."""
    (report,) = _mission_reports(
        config,
        number,
        number,
        sample_turns=sample_turns,
        include_shielding=include_shielding,
        workers=workers,
    )
    return report
