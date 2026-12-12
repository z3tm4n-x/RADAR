"""Paired, pre-shielding OST / historical AE8-AP8 / local IRENE Mean audit.

Offline diagnostic only. The optional CLI inputs are external; neither IRENE
nor this comparison is used by the RADAR calculation pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np

from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound
from radar.core.types import AssessmentMode
from radar.erb.constants import OST_ERB_OUTER_L_BOUNDARY
from radar.erb.field import ost_l_shell_b_over_b0_for_orbit
from radar.erb.irbem import AE8_LIMITS, AP8_LIMITS, Track, historical_tracks
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel, _evaluate_map
from radar.erb.model import OstErbModel, _ost_erb_solar_max_fraction
from radar.erb.orbit import ErbOrbitSample
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.erb.trajectory import sample_erb_trajectory
from radar.geomagnetic.ost_orbit import EARTH_RADIUS_KM, OST_GRAVITATIONAL_PARAMETER_KM3_S2
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts.check_erb_sampling import SCENARIOS

EPOCH_MJD = 61041.0  # 2026-01-01 00:00 UTC
TURNS = 10


def trajectory(name: str, steps: int) -> tuple[tuple[ErbOrbitSample, ...], np.ndarray]:
    orbit = SCENARIOS[name].orbit
    samples = sample_erb_trajectory(orbit, steps_per_orbit=steps, orbits=TURNS)
    a = EARTH_RADIUS_KM + (orbit.perigee_altitude_km + orbit.apogee_altitude_km) / 2
    dt = 2 * pi * sqrt(a**3 / OST_GRAVITATIONAL_PARAMETER_KM3_S2) / steps
    xyz = np.array([
        (s.radius_km * sin(s.theta_rad) * cos(s.longitude_rad),
         s.radius_km * sin(s.theta_rad) * sin(s.longitude_rad),
         s.radius_km * cos(s.theta_rad))
        for s in samples
    ])
    times = EPOCH_MJD + (np.arange(len(samples)) + 0.5) * dt / 86400
    return samples, np.column_stack((times, xyz))


def _read_table(path: Path, header_count: int, labels: dict[int, str], suffix: str,
                positions: np.ndarray, width: int) -> tuple[np.ndarray, str, list[str]]:
    """Accept only the rounded, ordered IRENE 1.58.001 GEO-km export."""
    raw = path.read_bytes()
    lines = raw.decode("ascii").splitlines()
    if (len(lines) < header_count or not all(s.startswith("#") for s in lines[:header_count])
            or not lines[0].startswith("# Irene Model output file:")
            or lines[0].partition(":")[2].strip().replace("\\", "/").split("/")[-1] != path.name
            or not lines[header_count - 1].rstrip().endswith(suffix)):
        raise ValueError(f"{path.name}: wrong columns or units")
    for index, value in labels.items():
        if lines[index].partition(":")[2].strip() != value:
            raise ValueError(f"{path.name}: wrong header at line {index + 1}")
    data = np.loadtxt(lines[header_count:], delimiter=",", ndmin=2)
    if data.shape != (len(positions), 4 + width) or not np.isfinite(data).all():
        raise ValueError(f"{path.name}: incomplete or non-finite table")
    if (np.max(np.abs(data[:, 0] - positions[:, 0])) * 86400 > .00044
            or np.max(np.abs(data[:, 1:4] - positions[:, 1:4])) > 5.1e-7):
        raise ValueError(f"{path.name}: time or geographic position mismatch")
    return data[:, 4:], hashlib.sha256(raw).hexdigest(), lines[:header_count]


def read_irene(folder: Path, name: str, positions: np.ndarray,
               energies: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Never infer zero flux from an invalid IRENE Lm (e.g. -1e31)."""
    version = "1.58.001"
    system = "GEO (Geographic) Cartesian in km"
    path = folder / f"{name}_out_mean_flux.txt"
    if (positions.ndim != 2 or positions.shape[1] != 4 or not len(positions)
            or not np.isfinite(positions).all() or (np.diff(positions[:, 0]) <= 0).any()):
        raise ValueError("Expected finite, ordered MJD/GEO rows")
    flux, sha, header = _read_table(
        path, 14, {1: version, 3: name, 4: {"AP9": "H+", "AE9": "e-"}[name],
                   5: "Integral", 6: "Omnidirectional", 9: "Modified Julian Date",
                   10: system, 11: "comma"}, "(#/cm^2/s)", positions, len(energies),
    )
    energy_line = header[7]
    if (not energy_line.startswith("# Energy levels (MeV):")
            or tuple(map(float, energy_line.partition(":")[2].split())) != energies):
        raise ValueError(f"{name}: mismatched energy thresholds")
    if (flux < 0).any() or (flux >= 1e30).any() or (np.diff(flux, axis=1) > 0).any():
        raise ValueError(f"{name}: invalid integral spectrum")
    aux, aux_sha, _ = _read_table(
        folder / f"{name}_out_adiabat.txt", 12,
        {1: version, 7: "Modified Julian Date", 8: system, 9: "comma"},
        "pitchAngle(deg),BLocal(nT),BEquat(nT),MLT(hr),BlocX(nT),BlocY(nT),BlocZ(nT),Lm,K,Phi,L*,Hmin(km),AlphaEq(deg)",
        positions, 13,
    )
    if not np.all(aux[:, 0] == 90):
        raise ValueError(f"{name}: expected 90 degree trace diagnostics")
    lm = aux[:, 7]
    valid = (lm > 0) & (lm < 1.e30)
    return flux, valid, {"flux_sha256": sha, "adiabat_sha256": aux_sha,
                         "nonzero_without_lm": int(np.count_nonzero(flux[~valid, 0]))}


def _channels(integrals: np.ndarray | None) -> dict | None:
    if integrals is None:
        return None
    values = -np.diff(integrals)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid mean band: check rising integral pairs; do not take abs")
    return {"band": float(integrals[0] - integrals[-1]), "bins": values.tolist()}


def _distance(left: dict | None, right: dict | None) -> float | None:
    """L1 distance of unit-integral **channel weights**, not densities."""
    if not left or not right or not left["band"] or not right["band"]:
        return None
    a, b = (np.asarray(s["bins"]) / s["band"] for s in (left, right))
    return float(np.sum(np.abs(a - b)))


def _ost_state(table, fields, interpolation) -> np.ndarray:
    values = np.full((len(fields), len(table.energies_mev)), np.nan)
    for i, point in enumerate(fields):
        if point.valid:
            row = table.bounded_vector(l_shell=point.l_shell, b_over_b0=point.b_over_b0,
                                       mode=interpolation)
            if row is not None:
                values[i] = row
    return values


def _ost_channels(states: tuple[np.ndarray, np.ndarray], selected: np.ndarray,
                  fraction: float, edges: tuple[float, ...]) -> dict | None:
    # Appendix E.5, then E.3: retain the original state weights and duration.
    if not any(np.isfinite(s[selected, 0]).any() for s in states):
        return None
    mean = sum(w * np.nansum(s[selected], axis=0)
               for s, w in zip(states, (1 - fraction, fraction), strict=True)) / len(selected)
    # Integrate each pair directly to avoid subtracting two rounded cumulative sums.
    bins = [
        integrate_differential_spectrum_finite_upper_bound(
            energies=edges[i:i + 2], differential_values=mean[i:i + 2],
            upper_energy_bound=edges[i + 1],
        )[0]
        for i in range(len(edges) - 1)
    ]
    return {"band": float(sum(bins)), "bins": [float(x) for x in bins]}


def _masked_map(table, track: Track, selected: np.ndarray, edges: tuple[float, ...], proton: bool):
    # Keep one row per time step. Never recompute the mean on a shortened orbit.
    masked = replace(track, shell=np.where(selected, track.shell, np.nan))
    return _evaluate_map(table, masked, edges, proton=proton)


def compare(folder: Path, positions: np.ndarray, fields, tracks: tuple[Track, Track],
            fraction: float, proton: bool) -> dict:
    if not 0 < fraction < 1:
        raise ValueError("This audit requires a mission sampling both solar states.")
    n = len(positions)
    if not n or len(fields) != n or any(len(t.shell) != n for t in tracks):
        raise ValueError("Unpaired positions")
    model = OstErbModel()
    tables = model._tables()
    low, high = ((tables.proton_min, tables.proton_max) if proton
                 else (tables.electron_min, tables.electron_max))
    edges = low.energies_mev
    if edges != high.energies_mev:
        raise ValueError("OST MIN/MAX threshold mismatch")
    prefix = "AP" if proton else "AE"
    nine, valid9, metadata = read_irene(folder, prefix + "9", positions, edges)
    maps = load_ae8_ap8_radbelt_maps()
    states = (_ost_state(low, fields, model.interpolation),
              _ost_state(high, fields, model.interpolation))
    ost_pair = np.isfinite(states[0][:, 0]) & np.isfinite(states[1][:, 0])
    low_track, high_track = tracks[0], tracks[1 if proton else 0]
    limits = AP8_LIMITS if proton else AE8_LIMITS
    pair8 = low_track.in_range(limits) & high_track.in_range(limits)
    common89 = pair8 & valid9
    common = common89 & ost_pair
    result = {
        "edges_mev": list(edges), "irene": metadata,
        "ost_min": int(np.isfinite(states[0][:, 0]).sum()),
        "ost_max": int(np.isfinite(states[1][:, 0]).sum()),
        "ost_both": int(ost_pair.sum()), "both8": int(pair8.sum()),
        "lm9": int(valid9.sum()), "common89_count": int(common89.sum()),
        "common_count": int(common.sum()),
    }
    # For every lower threshold, retain the same finite upper endpoint.
    # This is an IRENE contribution outside OST support, not missing OST flux.
    bands9 = nine[:, :-1] - nine[:, -1:]
    fractions = [
        float(outside / total) if total > 0 else None
        for outside, total in zip(bands9[valid9 & ~ost_pair].sum(axis=0),
                                  bands9[valid9].sum(axis=0), strict=True)
    ]
    result["fraction9_outside_ost_pair"] = fractions[0]
    result["fraction9_outside_ost_pair_to_last_edge"] = fractions
    for scope, selected in (("available", np.ones(n, dtype=bool)),
                            ("common89", common89), ("common", common)):
        a = _masked_map(maps[prefix + "8MIN"], low_track, selected, edges, proton)
        b = _masked_map(maps[prefix + "8MAX"], high_track, selected, edges, proton)
        ost = None if scope == "common89" else _ost_channels(states, selected, fraction, edges)
        eight = _channels((1 - fraction) * a.mean_gt + fraction * b.mean_gt
                          if a.count or b.count else None)
        use9 = selected & valid9
        irene = _channels(nine[use9].sum(axis=0) / n if use9.any() else None)
        result[scope] = {
            "ost": ost, "model8": eight, "model9": irene,
            "shape_l1_ost_8": _distance(ost, eight), "shape_l1_ost_9": _distance(ost, irene),
            "shape_l1_8_9": _distance(eight, irene),
            "retained8_min_max": [a.count, b.count],
            "rising8_min_max": [a.rising_pairs, b.rising_pairs],
            "positive8_beyond_last_row_min_max": [a.outside_last_row, b.outside_last_row],
        }
    return result


def evaluate(name: str, steps: int, folder: Path) -> dict:
    samples, positions = trajectory(name, steps)
    model = OstErbModel()
    fields = ost_l_shell_b_over_b0_for_orbit(samples, model._igrf_coefficients())
    tracks = historical_tracks(samples)
    return report(name, steps, folder, positions, fields, tracks)


def report(name: str, steps: int, folder: Path, positions: np.ndarray, fields,
           tracks: tuple[Track, Track]) -> dict:
    if len(positions) != TURNS * steps:
        raise ValueError("Incomplete ten-orbit track")
    cfg = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.CUMULATIVE)
    solar = build_calculation_solar_activity(cfg)
    fraction = _ost_erb_solar_max_fraction(
        mission=cfg.mission, reference_start_year=solar.reference_start_year, solar_activity=solar,
    )
    return {
        "status": "INCOMPLETE", "orbit": name, "steps_per_orbit": steps,
        "positions": len(positions), "denominator": len(positions),
        "ost": OstErbModel().version, "model8": McIlwainAe8Ap8ErbModel.version,
        "model9": "IRENE 1.58.001 Mean", "epoch_mjd": EPOCH_MJD,
        "quantity": "omnidirectional mean contributions before shielding, cm^-2 s^-1",
        "solar_max_fraction_ost_and_8": fraction,
        "ost_trace_warnings": sum(bool(s.incomplete_reasons) for s in fields),
        "ost_outer": sum((s.classifier_l_shell or 0.) > OST_ERB_OUTER_L_BOUNDARY for s in fields),
        "p": compare(folder, positions, fields, tracks, fraction, True),
        "e": compare(folder, positions, fields, tracks, fraction, False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbit", choices=SCENARIOS, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--positions", action="store_true", help="Export MJD and GEO km as CSV")
    mode.add_argument("--irene", type=Path, help="Directory of matching integral and adiabat files")
    args = parser.parse_args()
    if args.positions:
        _, positions = trajectory(args.orbit, args.steps)
        with args.output.open("x", encoding="ascii") as stream:
            np.savetxt(stream, positions, delimiter=",", fmt="%.12f")
    else:
        write_new_json_report(args.output, evaluate(args.orbit, args.steps, args.irene))


if __name__ == "__main__":
    main()
