"""Diagnostic comparison of two nested IRENE Mean samples, before shielding."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from math import floor, fsum, isclose
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar.core.project import MissionConfig, OrbitConfig
from radar.core.types import OrbitType
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene import AE9_KNOTS_MEV, AP9_KNOTS_MEV, _period
from radar.erb.irene_cli import run_irene
from radar.erb.irene_io import IRENE_VERSION
from radar.erb.irene_mission import SEED, cell_widths, mission_blocks, turn_design
from radar.report_io import write_new_json_report

ORBITS = {
    "LEO": OrbitConfig.circular(400.0, 60.0),
    "GEO": OrbitConfig.circular(36000.0, 0.0),
    "HEO": OrbitConfig(OrbitType.ELLIPTIC, 600.0, 40000.0, 63.0, 0.0),
}
MISSION = MissionConfig(2026, 10, sep_exceedance_probability=0.1)
DURATION = MISSION.lifetime_years * ERB_SECONDS_PER_YEAR
EPOCH = (date(MISSION.launch_year, 1, 1) - date(1858, 11, 17)).days
GRIDS = {"proton": AP9_KNOTS_MEV, "electron": AE9_KNOTS_MEV}
Record = dict[str, Any]
Array = NDArray[np.float64]


def _difference(a: float, b: float) -> float | None:
    return float(100 * (b - a) / b) if b else None


def _spectrum(grid: tuple[float, ...], coarse: Array, fine: Array) -> Record:
    # IRENE linearly interpolates between native knots. Commuting this
    # interpolation with the time integral is valid for fluence, not maxima.
    a, b = [float((y[:-1] + y[1:]) @ np.diff(grid) / 2) for y in (coarse, fine)]
    return dict(
        x=grid,
        y=fine.tolist(),
        coarse_y=coarse.tolist(),
        change_pct=[_difference(u, v) for u, v in zip(coarse, fine, strict=True)],
        integral_change_pct=_difference(a, b),
        integral_per_cm2=b,
        coarse_integral_per_cm2=a,
    )


def _case(orbit: OrbitConfig, count: int, home: Path) -> Record:
    period = _period(orbit)
    complete = floor(DURATION / period)
    turns = turn_design(complete, count)[0]
    coarse = turn_design(complete, count // 2)[0]
    if not np.array_equal(coarse, turns[: len(coarse)]):
        raise ValueError("Non-nested IRENE turn samples.")
    cells = len(cell_widths(orbit))
    # mission_blocks emits whole turns in chronological order, then integrates
    # the fractional last turn directly. The nested subset doubles the weight
    # of selected complete turns only. The tail has unit weight in both runs.
    factor = 2.0 * np.isin(np.sort(turns), coarse)
    sums: list[list[float]] = [[], []]
    values = {s: [np.zeros(len(x)), np.zeros(len(x))] for s, x in GRIDS.items()}
    digests = {s: [sha256(), sha256()] for s in GRIDS}
    rows = 0
    last = -np.inf
    for block in mission_blocks(orbit, EPOCH, DURATION, sample_turns=count):
        p, dt = block.positions, block.seconds
        if (
            p[0, 0] <= last
            or (np.diff(p[:, 0]) <= 0).any()
            or (dt <= 0).any()
            or not np.isfinite(dt).all()
            or p[-1, 0] >= EPOCH + DURATION / 86400
        ):
            raise ValueError("Invalid IRENE mission trajectory.")
        last = float(p[-1, 0])
        idx = np.arange(rows, rows + len(dt)) // cells
        weights = (dt * np.r_[factor, 1.0][idx], dt)
        for totals, w in zip(sums, weights, strict=True):
            totals.append(float(w.sum()))
        data = run_irene(p, AP9_KNOTS_MEV, AE9_KNOTS_MEV, home=home, scenario=None, workers=2)
        for (s, x), sample in zip(GRIDS.items(), data, strict=True):
            y = sample.flux
            if (
                y.shape != (len(dt), len(x))
                or not np.isfinite(y).all()
                or np.any(y < 0)
                or np.any(y >= 1e30)
            ):
                raise ValueError(f"{s}: invalid IRENE Mean rows.")
            for j, w in enumerate(weights):
                values[s][j] += w @ y
            digests[s][0].update(bytes.fromhex(sample.flux_sha256))
            digests[s][1].update(bytes.fromhex(sample.adiabat_sha256))
        rows += len(dt)
        print(f"{orbit.perigee_altitude_km:g} km: {rows} rows", flush=True)
    elapsed = [fsum(terms) for terms in sums]
    if not (count * cells <= rows <= (count + 1) * cells) or not all(
        isclose(t, DURATION, rel_tol=1e-12, abs_tol=1e-6) for t in elapsed
    ):
        raise ValueError("IRENE quadrature does not cover the requested lifetime.")
    return dict(
        orbit=asdict(orbit),
        complete_turns=complete,
        period_s=period,
        cells_per_turn=cells,
        sampled_turns_zero_based=turns.tolist(),
        quadrature_weight_sum_s=elapsed,
        rows=rows,
        tail_s=DURATION - complete * period,
        tail_rows=rows - count * cells,
        sha256_of_flux_file_digests={s: d[0].hexdigest() for s, d in digests.items()},
        sha256_of_adiabat_file_digests={s: d[1].hexdigest() for s, d in digests.items()},
        spectra={s: _spectrum(grid, *values[s]) for s, grid in GRIDS.items()},
    )


def report(home: Path, count: int) -> Record:
    if type(count) is not int or count < 4 or count > 512 or count & (count - 1):
        raise ValueError("Choose a power of two from 4 through 512.")
    return dict(
        schema="radar.k46.irene_mean.turn_sample.v1",
        status="INCOMPLETE",
        normative_export_allowed=False,
        model=f"IRENE {IRENE_VERSION} AE9/AP9 Mean",
        scope="Incident trapped particles only; not a full mission integration or peak.",
        mission=asdict(MISSION),
        kp=3,
        not_applied=["kp", "solar_activity_level", "sep_exceedance_probability"],
        epoch_mjd=EPOCH,
        duration_s=DURATION,
        coordinates="MJD_UTC_GEO_km",
        angular_basis="omnidirectional_4pi",
        x_unit="MeV",
        y_unit="cm^-2 MeV^-1",
        interpolation="linear on native knots, no extrapolation",
        time_sampling="stratified_turn_estimate",
        sample_turns=[count // 2, count],
        sobol_seed=SEED,
        weighting="N_complete/n for each sampled orbit; fractional tail unscaled",
        change_pct="100*(fine-coarse)/fine; null at zero fine; not an uncertainty bound",
        convergence="not_certified",
        orbits={name: _case(orbit, count, home) for name, orbit in ORBITS.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turns", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_new_json_report(args.output, report(args.home.resolve(), args.turns))


if __name__ == "__main__":
    main()
