"""Low-L sensitivity experiment, NOT a new AP8 correction or an OST flight result.

Compare differential OST A.2.1 / A.2.2 with AP8 integral thresholds in
identical coordinates. The two tables are not demonstrably the directional
model of Kuznetsov & Nikolayeva (2012). Never infer a correction from a ratio.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from radar.core.profiles import ERB_PROJECT_PROFILES
from radar.core.project import OrbitConfig
from radar.core.types import AssessmentMode
from radar.core.units import Unit
from radar.erb import mcilwain as lm
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irbem import Track, historical_peak_track, historical_tracks
from radar.erb.model import _ost_erb_solar_max_fraction
from radar.erb.orbit import sample_erb_orbit_grid, sample_erb_orbit_point
from radar.erb.ost_tables import OstErbFluxTable, load_ost_erb_appendix_a_tables
from radar.erb.radbelt import RadbeltAscMap
from radar.erb.refinement import probe_periodic_peaks
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts.check_erb_sampling import SCENARIOS

Record = dict[str, Any]
LIMIT = 1.5
SEARCH = ("ap8", "substituted", "substituted_regular", "substituted_power")


def _band_flux(energy: tuple[float, ...], rows: np.ndarray, edges: tuple[float, ...],
               *, power: bool = False) -> np.ndarray:
    """Exact integral of each piece; power interpolation reverts to linear at zeros."""
    e = np.asarray(energy)
    if (rows.ndim != 2 or rows.shape[1] != len(e) or not np.isfinite(rows).all()
            or (rows < 0).any() or len(edges) < 2 or not (np.diff(e) > 0).all()
            or not (np.diff(edges) > 0).all() or edges[0] < e[0] or edges[-1] > e[-1]):
        raise ValueError("Invalid or out-of-range energy projection.")
    out = np.zeros((len(rows), len(edges) - 1))
    for j, (a, b) in enumerate(zip(edges, edges[1:])):
        for i, (x, y) in enumerate(zip(e, e[1:])):
            lo, hi = max(x, a), min(y, b)
            if hi <= lo:
                continue
            u, v = rows[:, i], rows[:, i + 1]
            piece = (hi - lo) * (u + (v - u) * ((lo + hi) / 2 - x) / (y - x))
            if power:
                active = (u > 0) & (v > 0)
                k = np.log(v[active] / u[active]) / np.log(y / x)
                z = (k + 1) * np.log(hi / lo)
                factor = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
                piece[active] = u[active] * (lo / x)**k * lo * np.log(hi / lo) * factor
            out[:, j] += piece
    return out


def _bands(native: RadbeltAscMap, shell: float, ratio: float,
           edges: tuple[float, ...]) -> Record:
    trace: list[int] = []
    logs = native.log_integral_flux_gt_e(l_shell=shell, b_over_b0=ratio,
                                         energies_mev=edges, trace=trace)
    flux = np.array([10.**x if x > 0 else 0. for x in logs])
    return {"ap8": (-np.diff(flux)).tolist(), "threshold_flags": trace}


def _nodes(table: OstErbFluxTable, native: RadbeltAscMap) -> Record:
    """All adjacent common bands; preserve signed differences and both edge masks."""
    if native.name != "AP8" + table.solar_state.upper():
        raise ValueError("Solar state mismatch.")
    e = table.energies_mev
    rows = []
    for shell in table.shells:
        if shell.l_shell > LIMIT:
            break
        values = np.asarray(shell.flux)
        linear = _band_flux(e, values, e)
        power = _band_flux(e, values, e, power=True)
        for i, ratio in enumerate(shell.b_over_b0):
            point = _bands(native, shell.l_shell, ratio, e)
            if shell.l_shell == LIMIT:
                right = LIMIT + 1 / native.descriptor[4]
                point["next_ap8"] = dict(L=right, **_bands(native, right, ratio, e))
            rows.append(dict(L=shell.l_shell, B_over_B0=ratio, ost_linear=linear[i].tolist(),
                             ost_power=power[i].tolist(), **point))
    return dict(edges=e, unit="cm^-2 s^-1", rows=rows)


def _matched_band(native: RadbeltAscMap, track: Track, matched: np.ndarray) -> Record:
    """Direct 5–30 MeV thresholds, not a cut through the logarithmic output bins."""
    local = np.empty((len(matched), 1))
    state = lm._evaluate_map(native, track, (5., 30.), proton=True, local=local)
    if state.rising_pairs:
        raise ArithmeticError("Rising AP8 thresholds in the control band.")
    flux = local[:, 0] * 25
    positive = flux > 0
    low = state.valid & (track.shell <= LIMIT)
    return {
        key: dict(positive=int((positive & mask).sum()), positions=int(mask.sum()),
                  contribution_cm2_s=float(flux[mask].sum() / len(matched)))
        for key, mask in (("all", state.valid), ("low_l", low), ("matched", matched))
    }


def _state(table: OstErbFluxTable, native: RadbeltAscMap, track: Track, *,
           channels: Record | None = None, probe_only: bool = False) -> tuple[Record, Record, Record]:
    """Uniform circular ensemble. Time averages always keep the full denominator."""
    edges = lm._PROTON_EDGES
    widths = np.diff(edges)
    if table.energies_mev[-1] != edges[-1]:
        raise ValueError("Unexpected upper edge.")
    first = int(np.searchsorted(edges, table.energies_mev[0]))
    local = np.empty((len(track.shell), len(widths)))
    ap8 = lm._evaluate_map(native, track, edges, proton=True, local=local)
    low = ap8.valid & (track.shell <= LIMIT)
    eligible = low & (track.shell >= table.l_grid[0])
    matched = np.zeros_like(eligible)
    rows = []
    for i in np.flatnonzero(eligible):
        row = table.bounded_vector(l_shell=float(track.shell[i]), b_over_b0=float(track.ratio[i]))
        if row is not None:
            matched[i] = True
            rows.append(row)
    if not rows and not probe_only:
        raise ValueError("No compatible low-L positions.")
    usable = matched[:, None] & (np.arange(len(widths)) >= first)
    regular = usable & (ap8.flags == 0) & (local >= 0)
    coverage = dict(
        ap8_5_30_mev=None if probe_only else _matched_band(native, track, matched),
        field=track.field, samples=len(track.shell), missing_coordinates=int((~ap8.valid).sum()),
        low=int(low.sum()), inside_l_interval=int(eligible.sum()),
        ost_positions=int(matched.sum()), missing_ost_positions=int((eligible & ~matched).sum()),
        first_replaced_bin_zero_based=first, regular_overlap_per_bin=regular.sum(axis=0).tolist(),
        ap8_negative_pairs=ap8.rising_pairs, matched_negative_pairs=int((usable & (local < 0)).sum()),
        matched_zero_pairs=int((usable & (local == 0)).sum()),
        matched_special_pairs=int((usable & (ap8.flags != 0)).sum()),
    )
    means, peaks = {}, {}

    def collect(label: str, values: np.ndarray) -> None:
        # A negative difference is not a peak, nor a positive contribution.
        # Preserve its sign when averaging, as in the actual AP8 source.
        if not probe_only:
            means[label] = values[ap8.valid].sum(axis=0) / len(local)
        peaks[label] = values[ap8.valid].max(axis=0, initial=0.)
        if channels is not None and label in SEARCH:
            channels[label] = values

    collect("ap8", local)
    collect("low_l_ap8", np.where(low[:, None], local, 0.))
    collect("ap8_matched", np.where(usable, local, 0.))
    source = np.asarray(rows).reshape(-1, len(table.energies_mev))
    for power in (False, True):
        changed = local.copy()
        changed[matched, first:] = _band_flux(
            table.energies_mev, source, edges[first:], power=power,
        ) / widths[first:]
        if power:
            collect("substituted_power", changed)
        else:
            collect("substituted", changed)
            collect("substituted_regular", np.where(regular, changed, local))
            collect("ost_matched", np.where(usable, changed, 0.))
    if not probe_only and not np.allclose(
        means["ap8"], -np.diff(ap8.mean_gt) / widths, rtol=1e-10, atol=1e-12,
    ):
        raise ArithmeticError("AP8 sum does not reproduce the original threshold differences.")
    return coverage, means, peaks


def _refine(orbit: OrbitConfig, table: OstErbFluxTable, native: RadbeltAscMap,
            width: int, rounds: int, channels: Record, peaks: Record) -> int:
    """All proton hypotheses search independently but see the same union of probes."""
    count = 0

    def evaluate(angles: list[tuple[float, float]]) -> np.ndarray:
        nonlocal count
        samples = tuple(sample_erb_orbit_point(
            perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
            inclination_deg=orbit.inclination_deg, argument_of_perigee_deg=orbit.argument_of_perigee_deg,
            mean_anomaly_rad=m, raan_rad=node,
        ) for m, node in angles)
        batch: Record = {}
        _, _, extra = _state(table, native, historical_peak_track(samples),
                             channels=batch, probe_only=True)
        count += len(samples)
        for label, value in extra.items():
            np.maximum(peaks[label], value, out=peaks[label])
        return np.column_stack([batch[key] for key in SEARCH])

    base = np.column_stack([channels[key] for key in SEARCH])
    probe_periodic_peaks(base, width, rounds, evaluate)
    return count


def _spectrum(values: Record, unit: Unit) -> Record:
    edges = lm._PROTON_EDGES
    if any((v < 0).any() or not np.isfinite(v).all() for v in values.values()):
        raise ArithmeticError("Negative or nonfinite resulting density.")
    return dict(edges=edges, unit=unit.value,
                integrals={k: float(v @ np.diff(edges)) for k, v in values.items()},
                **{k: v.tolist() for k, v in values.items()})


def run(*, double: bool = False, refine: bool = False) -> Record:
    cfg = build_stage4_reference_config(
        SCENARIOS["LEO"], AssessmentMode.PEAK, profile=ERB_PROJECT_PROFILES["AE8/AP8"],
    )
    orbit = cfg.orbit
    solar = build_calculation_solar_activity(cfg)
    w = _ost_erb_solar_max_fraction(
        mission=cfg.mission, reference_start_year=solar.reference_start_year, solar_activity=solar,
    )
    seconds = cfg.mission.lifetime_years * ERB_SECONDS_PER_YEAR
    a, n = lm.engineering_grid(orbit)
    if double:
        a, n = 2*a, 2*n
    grid = sample_erb_orbit_grid(
        perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
        inclination_deg=orbit.inclination_deg, argument_of_perigee_deg=orbit.argument_of_perigee_deg,
        anomaly_samples=a, node_samples=n,
    )
    if grid.phase_weights or orbit.perigee_altitude_km != orbit.apogee_altitude_km:
        raise ValueError("Only a uniform circular ensemble is supported.")
    tables = load_ost_erb_appendix_a_tables()
    maps = load_ae8_ap8_radbelt_maps()
    nodes, coverage, means, peaks = {}, {}, {}, {}
    rounds = 9 if refine else 0
    probes = 0
    for table, field in zip((tables.proton_min, tables.proton_max),
                            historical_tracks(grid.samples), strict=True):
        name = "AP8" + table.solar_state.upper()
        nodes[name] = _nodes(table, maps[name])
        channels: Record | None = {} if rounds and name == "AP8MIN" else None
        coverage[name], means[name], peaks[name] = _state(table, maps[name], field, channels=channels)
        if channels is not None:
            probes = _refine(orbit, table, maps[name], a, rounds, channels, peaks[name])
    fluence = {key: ((1-w)*val + w*means["AP8MAX"][key])*seconds
               for key, val in means["AP8MIN"].items()}
    spectra = {
        "proton maximum_flux": _spectrum(peaks["AP8MIN"], Unit.DIFFERENTIAL_FLUX),
        "proton mission_fluence": _spectrum(fluence, Unit.DIFFERENTIAL_FLUENCE),
    }
    return dict(
        schema="radar.stage4.ap8_low_l.v1", status="INCOMPLETE", normative_export_allowed=False,
        nodes=nodes,
        orbit=dict(parameters=asdict(orbit), mission=asdict(cfg.mission), max_fraction=w,
                   grid=[a, n], peak_rounds=rounds, peak_extra_samples=probes,
                   seconds=seconds, coverage=coverage, spectra=spectra),
        scope=(
            "Sensitivity only. Same historical AP8 coordinates, not OST magnetic coordinates. "
            "Substitute only bounded OST values on full native bins and L <= 1.5; retain "
            "AP8 elsewhere. Linear energy projection except substituted_power. "
            "substituted_regular excludes special or inverted AP8 pairs from substitution. "
            "Matched arrays are contributions on the replaced subset only; no weight "
            "redistribution. Peak envelopes are nonadditive; probes have no time weight. "
            "No extrapolation, no inference about the origin or accuracy of either table."
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--double", action="store_true", help="Double both orbital axes.")
    parser.add_argument("--refine-peaks", action="store_true", help="Nine paired peak search rounds.")
    parser.add_argument("--al", action="store_true", help="Also compare the two cases through Al.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path.")
    report = run(double=args.double, refine=args.refine_peaks)
    if args.al:
        from scripts.check_ae8_transport import low_l_transport
        report["shielding"] = low_l_transport(report)
    write_new_json_report(args.output, report)
