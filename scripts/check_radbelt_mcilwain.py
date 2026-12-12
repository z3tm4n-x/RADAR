"""Offline coordinate sensitivity experiment; not a new RADAR source.

Run in a separate validation environment with SpacePy 0.8.0. Only the
coordinates vary; keep RADBELT bins, solar weights and full-grid denominator.
"""
from __future__ import annotations

import argparse
from math import cos, sin
from pathlib import Path

import numpy as np

from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM, ERB_SECONDS_PER_YEAR
from radar.erb.field import trace_l_shell_b_over_b0_for_orbit
from radar.erb.model import AE8_AP8_ELECTRON_ENERGIES_MEV, AE8_AP8_PROTON_ENERGIES_MEV
from radar.erb.orbit import sample_erb_orbit_grid
from radar.erb.radbelt import RADBELT_LOG_BIN_RATIO
from radar.erb.resources import load_ae8_ap8_radbelt_maps, load_igrf14_coefficients
from radar.validation.report_io import write_new_json_report

# Altitude km, inclination degrees, years, solar maximum fraction (first
# year of a mean cycle, monthly OST weights frozen for the paired replay).
CASES = {
    "leo370": (370, 97, 8, 0.5990777666999002),
    "leo500": (500, 98, 10, 0.5207377866400797),
    "geo36000": (36000, 0, 10, 0.5207377866400797),
    "high42000": (42000, 51.7, 3, 0.22731804586241278),
}


def map_coordinates(signed_l: np.ndarray, local_nt: np.ndarray) -> np.ndarray:
    """IRBEM fly-in sign convention; mask missing data BEFORE taking abs."""
    if signed_l.ndim != 1 or local_nt.shape != signed_l.shape:
        raise ValueError("Expected paired magnetic vectors.")
    use = (
        np.isfinite(signed_l) & (signed_l != 0) & (signed_l > -1e30)
        & np.isfinite(local_nt) & (local_nt > 0)
    )
    coords = np.full((len(use), 2), np.nan)
    shell = np.abs(signed_l[use])
    coords[use, 0] = shell
    # Nominal double-precision constant. Leave ratios below one intact
    # for diagnostics: TRARA1 itself applies the floor.
    coords[use, 1] = local_nt[use] * shell**3 / 31165.3
    return coords


def _irbem(xyz: np.ndarray, internal: int) -> tuple[np.ndarray, int]:
    from spacepy import coordinates, irbempy, time

    # This IRBEM revision uses year + DOY / days_in_year for option 2=1.
    # Last day of leap year 1984 selects exactly 1985.0, NOT 1985.5.
    r = irbempy.get_Lstar(
        time.Ticktock(["1984-12-31T00:00:00"] * len(xyz), "ISO"),
        coordinates.Coords(xyz, "GEO", "car", use_irbem=True),
        alpha=[90], extMag="0", options=[0, 1, 2, 0, internal],
    )
    signed = np.asarray(r["Lm"]).ravel()
    coords = map_coordinates(signed, np.asarray(r["Blocal"]).ravel())
    return coords, int(((signed < 0) & np.isfinite(coords[:, 0])).sum())


def reduce_pair(
    low: np.ndarray, high: np.ndarray, *, fraction: float, peak_min: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Unavailable states have no term; retain the weights of known terms."""
    if low.ndim != 2 or not len(low) or low.shape != high.shape or not 0 <= fraction <= 1:
        raise ValueError("Invalid flux arrays or solar fraction.")
    for values in (low, high):
        if (np.isinf(values).any() or (values < 0).any()
                or (np.isnan(values).any(axis=1) != np.isnan(values).all(axis=1)).any()):
            raise ValueError("Expected complete nonnegative rows or missing traces.")
    peak = low if peak_min else high
    weighted = [(w, m) for w, m in ((1 - fraction, low), (fraction, high))
                if w and np.isfinite(m).any()]
    mean = None
    if weighted:
        terms = sum(w * np.nan_to_num(m) for w, m in weighted)
        mean = np.cumsum(terms, axis=0)[-1] / len(low)
    return mean, np.nanmax(peak, axis=0) if np.isfinite(peak).any() else None


def compare(
    tracks: dict[str, np.ndarray], fraction: float, seconds: float,
) -> dict:
    maps = load_ae8_ap8_radbelt_maps()
    variants = {"lm_igrf": ("igrf", "igrf"), "lm_historical": ("jc60", "gsfc")}
    if "native" in tracks:
        variants["radar_v4"] = ("native", "native")
    common = np.logical_and.reduce([np.isfinite(t).all(axis=1) for t in tracks.values()])
    report = {"all_coordinates_known": int(common.sum()), "spectra": {}}
    for model, grid in (("AP8", AE8_AP8_PROTON_ENERGIES_MEV),
                        ("AE8", AE8_AP8_ELECTRON_ENERGIES_MEV)):
        widths = np.diff((*grid, grid[-1] * RADBELT_LOG_BIN_RATIO))
        for variant, (sun_min, sun_max) in variants.items():
            sources = [sun_min, sun_max if model == "AP8" else sun_min]
            pair = []
            for state, source in zip(("MIN", "MAX"), sources, strict=True):
                table = maps[model + state]
                flux = np.full((len(common), len(grid)), np.nan)
                for j, (shell, b) in enumerate(tracks[source].tolist()):
                    if np.isfinite(shell) and np.isfinite(b):
                        flux[j] = table.differential_flux_bins(
                            l_shell=shell, b_over_b0=b, lower_energies_mev=grid,
                        )
                pair.append(flux)
            entry = {"field_min_max": sources, "lower_mev": grid}
            for domain, selection in (("available", pair), ("common", [
                np.where(common[:, None], values, np.nan) for values in pair
            ])):
                mean, peak = reduce_pair(*selection, fraction=fraction, peak_min=model == "AP8")
                quantities = {
                    "mean": mean, "peak": peak,
                    "fluence": None if mean is None else mean * seconds,
                }
                entry[domain] = {
                    kind: None if value is None else {
                        "bins": value.tolist(), "band": float(value @ widths)
                    } for kind, value in quantities.items()
                }
            report["spectra"][model + "_" + variant] = entry
    return report


# Common integral thresholds for the IRENE and offline AE8/AP8 replay.
# These are NOT the RADBELT differential-bin grid.
THRESHOLDS_MEV = {
    "AP8": (0.2, 0.5, 1, 2, 5, 10, 20, 30, 50, 100, 150, 200, 300),
    "AE8": (0.16, 0.2, 0.3, 0.5, 0.6, 1, 2, 3, 4, 5, 6, 6.5),
}


def _in_domain(model: str, coords: np.ndarray) -> np.ndarray:
    """IRBEM AE8_AP8.f:221-227 wrapper bounds, not evidence of contour support."""
    # The Fortran 1.2 literal is single precision, promoted to double.
    lo, hi = {"AP8": (1., 11.), "AE8": (float(np.float32(1.2)), 12.)}[model]
    shell, ratio = coords.T
    return (np.isfinite(coords).all(axis=1) & (shell >= lo) & (shell <= hi)
            & (ratio > 0))


def _aep8(name: str, coords: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Independent map evaluation only. Never convert GEO via EarthLocation."""
    import aep8
    from astropy import units as u

    model = aep8.model(name[1].lower(), name[3:].lower())
    with np.errstate(invalid="raise", over="raise"):
        flux = model.integral_flux_for_geomagnetic_coordinates(
            coords[:, :1], coords[:, 1:], energies * u.MeV,
        )
    return flux.to_value(1 / (u.cm**2 * u.s))


def compare_integrals(tracks: dict[str, np.ndarray], fraction: float) -> dict:
    """Keep unknown rows and signed channels explicit; compare before averaging."""
    maps = load_ae8_ap8_radbelt_maps()
    report = {}
    for model, grid in THRESHOLDS_MEV.items():
        edges = np.array(grid)
        pair = []
        checks = {}
        for state in ("MIN", "MAX"):
            name = model + state
            field = "gsfc" if name == "AP8MAX" else "jc60"
            coords = tracks[field]
            valid = _in_domain(model, coords)
            known = coords[valid]
            flux = np.full((len(coords), len(grid)), np.nan)
            checks[state] = check = {
                "field": field, "missing_trace": int((~np.isfinite(coords).all(axis=1)).sum()),
                "retained": len(known), "samples": len(coords), "values_checked": 0,
            }
            if len(known):
                # TRARA converts the scaled field ratio to a signed Fortran integer.
                if np.any(known[:, 1] > 1 + np.iinfo(np.int32).max / maps[name].descriptor[5]):
                    raise ValueError(f"{name}: field ratio exceeds the TRARA integer range.")
                for j, (shell, b) in zip(np.flatnonzero(valid), known.tolist(), strict=True):
                    logs = maps[name].log_integral_flux_gt_e(
                        l_shell=shell, b_over_b0=b, energies_mev=grid,
                    )
                    flux[j] = [10.**x if x > 0 else 0. for x in logs]
                ref = _aep8(name, known, edges)
                values = flux[valid]
                if ref.shape != values.shape or not np.isfinite(ref).all() or (ref < 0).any():
                    raise ValueError(f"{name}: invalid integral reference.")
                diff = np.abs(values - ref)
                positive = (values > 0) & (ref > 0)
                check.update(
                    values_checked=ref.size,
                    support_disagreements=int(((values > 0) != (ref > 0)).sum()),
                    max_abs=float(diff.max()),
                    max_relative_positive=(float((diff[positive] / ref[positive]).max())
                                           if positive.any() else None),
                    rising_pairs=int((np.diff(values, axis=1) > 0).sum()),
                )
            pair.append(flux)
        mean, _ = reduce_pair(*pair, fraction=fraction, peak_min=model == "AP8")
        report[model] = {
            "checks": checks, "thresholds_mev": grid,
            "mean_gt_cm2_s": None if mean is None else mean.tolist(),
            "signed_mean_per_mev": None if mean is None else (-np.diff(mean) / np.diff(edges)).tolist(),
            "band_cm2_s": None if mean is None else float(mean[0] - mean[-1]),
        }
    return report


def run_case(name: str, scale: int, native: bool, *, check_integrals: bool = False) -> dict:
    alt, inc, years, weight = CASES[name]
    samples = sample_erb_orbit_grid(
        perigee_km=alt, apogee_km=alt, inclination_deg=inc,
        anomaly_samples=50 * scale, node_samples=36 * scale,
    ).samples
    xyz = np.array([
        (sin(s.theta_rad) * cos(s.longitude_rad), sin(s.theta_rad) * sin(s.longitude_rad),
         cos(s.theta_rad)) for s in samples
    ]) * np.array([s.radius_km / EARTH_REFERENCE_RADIUS_KM for s in samples])[:, None]
    tracks = {}
    negative = {}
    for key, internal in (("igrf", 0), ("jc60", 2), ("gsfc", 3)):
        tracks[key], negative[key] = _irbem(xyz, internal)
    if native:
        fields = trace_l_shell_b_over_b0_for_orbit(samples, load_igrf14_coefficients(epoch=1985.0))
        tracks["native"] = np.array([
            (s.l_shell, s.b_over_b0) if s.valid else (np.nan, np.nan) for s in fields
        ])
    result = {
        "case": name, "grid": [50 * scale, 36 * scale], "solar_max_fraction": weight,
        "years": years, "negative_lm_before_abs": negative,
        "traces": {key: {
            "valid": int(np.isfinite(t).all(axis=1).sum()),
            "below_ratio_floor": int((t[:, 1] < 1).sum()),
        } for key, t in tracks.items()},
        **compare(tracks, weight, years * ERB_SECONDS_PER_YEAR),
    }
    if check_integrals:
        from importlib.metadata import version

        result["integral_replay"] = {
            "aep8": version("aep8"),
            "scope": "Historical Lm, IRBEM L cut, fixed denominator, before shielding.",
            **compare_integrals(tracks, weight),
        }
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--include-native", action="store_true", help="Also trace RADAR v4 (slow)")
    parser.add_argument("--check-integrals", action="store_true",
                        help="Also compare historical-coordinate integral maps to offline aep8")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new report path.")
    import spacepy

    spacepy.config["ncpus"] = 1  # Avoid nested process pools for a single diagnostic.
    write_new_json_report(args.output, {
        "schema": "radar.stage4.radbelt-mcilwain.v1",
        "spacepy": spacepy.__version__, "status": "INCOMPLETE", "normative_export_allowed": False,
        "scope": "Fixed RADAR bins and map convention. Not IRBEM domain validation.",
        "band": "sum(bin width * density); sum of peaks is not a simultaneous peak",
        **run_case(args.case, args.scale, args.include_native, check_integrals=args.check_integrals),
    })


if __name__ == "__main__":
    main()
