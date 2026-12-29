"""Paired AP8 / AP8+KN2012 engineering experiment on identical orbit points.

This is not a third production profile. MIN only, whole energy bins only,
no extension of the paper's support and no suppression of negative AP8 pairs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from radar.core.project import CalculationConfig
from radar.erb import mcilwain as ap8
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irbem import AP8_LIMITS, Track, historical_peak_track, historical_tracks
from radar.erb.kn2012 import Array, MAX_L, MAX_MEV, MIN_L, MIN_MEV, omnidirectional_bins
from radar.erb.kn_field import EPOCH_UTC, kn_coordinates
from radar.erb.model import _ost_erb_solar_max_fraction
from radar.erb.orbit import ErbOrbitSample, sample_erb_orbit_grid, sample_erb_orbit_point
from radar.erb.radbelt import RadbeltAscMap
from radar.erb.refinement import probe_periodic_peaks
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.erb.workers import ae8_workers
from radar.local_cache import local_cache
from radar.project_io import read_project_file
from radar.report_io import write_new_json_report
from radar.solar_activity.model import build_calculation_solar_activity

EDGES = ap8._PROTON_EDGES
WIDTHS = np.diff(EDGES)
FIRST = int(np.searchsorted(EDGES, MIN_MEV))
STOP = int(np.searchsorted(EDGES, MAX_MEV, side="right")) - 1


def substitute_min(
    original: Array, shell: Array, ratio: Array,
) -> tuple[Array, np.ndarray]:
    """Keep AP8 outside KN support. An untraced AP8 row remains unavailable."""
    if shell.ndim != 1 or shell.shape != ratio.shape or original.shape != (len(shell), len(WIDTHS)):
        raise ValueError("Inconsistent positions or AP8 energy channels.")
    mask = (
        np.isfinite(original).all(axis=1) & np.isfinite(ratio) & (ratio >= 1.0)
        & (shell >= MIN_L) & (shell <= MAX_L)
    )
    trial = original.astype(float, copy=True)
    if mask.any():
        trial[mask, FIRST:STOP] = omnidirectional_bins(
            shell[mask], ratio[mask], EDGES[FIRST:STOP + 1],
        )
    return trial, mask


def _paired_min(
    points: tuple[ErbOrbitSample, ...], track: Track, table: RadbeltAscMap,
) -> tuple[Array, np.ndarray]:
    original = np.empty((len(points), len(WIDTHS)))
    ap8._evaluate_map(table, track, EDGES, proton=True, local=original)
    trial, mask = substitute_min(original, *kn_coordinates(points))
    return np.column_stack((original, trial)), mask


def _spectrum(density: Array) -> dict[str, object]:
    if not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError("Unavailable or inverted spectrum; cannot report as valid zero.")
    return {"density": density.tolist(), "integral": float(density @ WIDTHS)}


def compare(config: CalculationConfig, *, scale: int = 1) -> dict[str, object]:
    """Compare both time operators, using peak probes only for the envelope."""
    if scale not in (1, 2):
        raise ValueError("Choose scale 1 or 2.")
    orbit = config.orbit
    phase, node = ap8.engineering_grid(orbit)
    phase, node = 2 * scale * phase, 2 * scale * node
    grid = sample_erb_orbit_grid(
        perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
        inclination_deg=orbit.inclination_deg, argument_of_perigee_deg=orbit.argument_of_perigee_deg,
        anomaly_samples=phase, node_samples=node, true_anomaly=True,
    )
    weights = (np.tile(grid.phase_weights, node) / node if grid.phase_weights
               else np.full(len(grid.samples), 1.0 / len(grid.samples)))
    maps = load_ae8_ap8_radbelt_maps()
    jc, gsfc = historical_tracks(grid.samples)
    minimum, mask = _paired_min(grid.samples, jc, maps["AP8MIN"])
    maximum = ap8._evaluate_map(maps["AP8MAX"], gsfc, EDGES, proton=True, weights=weights)
    valid = jc.in_range(AP8_LIMITS)
    if not valid.any() or not maximum.count:
        raise ValueError("AP8 has no valid coordinates for a solar state.")
    avg_min = (weights[valid] @ minimum[valid]).reshape(2, -1)
    avg_max = -np.diff(maximum.mean_gt) / WIDTHS
    solar = build_calculation_solar_activity(config)
    w = _ost_erb_solar_max_fraction(
        mission=config.mission, reference_start_year=solar.reference_start_year,
        solar_activity=solar,
    )
    seconds = config.mission.lifetime_years * ERB_SECONDS_PER_YEAR
    fluence = ((1 - w) * avg_min + w * avg_max) * seconds
    peak = minimum.max(axis=0)

    def evaluate(angles: list[tuple[float, float]]) -> Array:
        points = tuple(sample_erb_orbit_point(
            perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
            inclination_deg=orbit.inclination_deg,
            argument_of_perigee_deg=orbit.argument_of_perigee_deg,
            true_anomaly_rad=f, raan_rad=raan,
        ) for f, raan in angles)
        rows, _ = _paired_min(points, historical_peak_track(points), maps["AP8MIN"])
        np.maximum(peak, rows.max(axis=0), out=peak)
        return rows

    probe_periodic_peaks(minimum, phase, 9, evaluate)
    return {
        "status": "diagnostic", "schema": "radar.ap8_kn2012.v1",
        "orbit": asdict(orbit), "mission": asdict(config.mission),
        "epoch_kn": EPOCH_UTC, "irbem_sha256": jc.irbem_sha256,
        "ap8max_weight": w, "shape": [phase, node], "edges_mev": list(EDGES),
        "ap8min_replacement_mev": [EDGES[FIRST], EDGES[STOP]],
        "ap8min_replacement_L": [MIN_L, MAX_L],
        "ap8min_replaced_time_fraction": float(weights[mask].sum()),
        "ap8min_untraced_time_fraction": float(weights[~valid].sum()),
        "ap8max_untraced_time_fraction": float(weights[~maximum.valid].sum()),
        "maximum_flux_cm2_s_mev": dict(zip(
            ("ap8", "trial"), map(_spectrum, peak.reshape(2, -1)), strict=True,
        )),
        "mission_fluence_cm2_mev": dict(zip(
            ("ap8", "trial"), map(_spectrum, fluence), strict=True,
        )),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=int, choices=(1, 2), default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists.")
    config = read_project_file(args.project).calculation_config
    with local_cache(args.cache_dir), ae8_workers(args.workers):
        result = compare(config, scale=args.scale)
    write_new_json_report(args.output, result)


if __name__ == "__main__":
    main()
