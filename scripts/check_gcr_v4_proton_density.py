"""Replay the archived OST-v4 proton spectrum and Al operator on nested grids.

The unit response factors out only the incident amplitude of the production
default (not the opt-in adaptive incident quadrature). Both window endpoints
stay fixed; counts remain fluxes in PEAK and fluences in CUMULATIVE. This is
a numerical sensitivity diagnostic on the represented protons, not a dose or
physics qualification. No production settings or reference data are changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from math import fsum, isclose
from pathlib import Path
from time import perf_counter

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.core.spectra import Spectrum1D
from radar.core.types import (
    AssessmentMode,
    Particle,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.gcr.event_grid import grid_sha256
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.gcr.penetration import apply_gcr_penetration_to_products, gcr_rigidity_grid_for_products
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_penetration import build_ost_penetration_function_for_config
from radar.shielding import proton_al_secondary as secondary
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.proton_grid_metrics import (
    bin_average_fixed_window_metrics,
    point_source_trapezoid_integral,
)
from radar.validation.report_io import write_new_json_report
from radar.validation.source_grid_matrix import refine_grid
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS,
    build_stage4_reference_config,
)

LEVELS = (1, 2, 4)
SHIELDS = (0.0, 0.01, 0.1, 1.0, 3.0, 10.0)
WINDOW = BASE[0], BASE[-1]
BASE_GRID_SHA256 = "df919f0a21a590101c3edd7c0889015273fd64239146b582d75a5abb02e64309"
Key = tuple[str, AssessmentMode]


def sources(level: int) -> dict[Key, Spectrum1D]:
    if grid_sha256(BASE) != BASE_GRID_SHA256:
        raise ValueError("This replay is pinned to the v4 81-centre baseline.")
    # v5 and v6 change only AKL-bearing ions. This H-only replay retains the v4
    # grid and source digests. v7 changed NEK for protons as well.
    if OST_GCR_SOURCE_VERSION not in {
        "ost_134_1044_2007_change_2_appendix_v_v4",
        "ost_134_1044_2007_change_2_appendix_v_v5",
        "ost_134_1044_2007_change_2_appendix_v_v6",
    }:
        raise ValueError(
            f"Archived v4 proton source unavailable with {OST_GCR_SOURCE_VERSION}. "
            "Run the historical replay from RADAR git revision 2528d0f."
        )
    cfg = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.CUMULATIVE)
    solar = build_calculation_solar_activity(cfg)
    grid = refine_grid(BASE, level)
    if (cfg.mission.launch_year, cfg.mission.lifetime_years, cfg.kp, len(solar.months)) != (
        2026,
        5,
        3,
        60,
    ):
        raise ValueError("Expected the five-year 2026 reference timeline.")
    model = OstGcrModel(energy_grid_mev_per_nucleon=grid, symbols=("H",), solar_activity=solar)
    outside = model.calculate(GcrModelInput(cfg.mission, solar)).products
    rigidities = gcr_rigidity_grid_for_products(outside)
    result = {}
    for orbit in STAGE4_REFERENCE_SCENARIOS:
        config = build_stage4_reference_config(orbit, AssessmentMode.CUMULATIVE)
        # Reproduce the access window of 4821e52, not the current v3 default.
        # The external GCR spectrum itself still covers the full five years.
        access = build_ost_penetration_function_for_config(
            config, rigidity_grid=rigidities, min_days=16.0, min_orbits=10,
            steps_per_orbit=60, max_samples=400000, mlt_sample_count=24,
        )
        if access.model_version != "appendix_zh_pointwise_access_v2":
            raise ValueError("This historical replay requires the v2 access operator.")
        for item in apply_gcr_penetration_to_products(products=outside, penetration=access):
            s = item.spectrum
            if s.quantity not in (
                SpectrumQuantity.DIFFERENTIAL_FLUENCE,
                SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
            ):
                continue
            assert s.assessment_mode is not None
            key = orbit.name, s.assessment_mode
            if (
                s.x != grid
                or key in result
                or (s.mission_duration_s is None) != (s.assessment_mode is AssessmentMode.PEAK)
            ):
                raise ValueError("Proton source grid/mode/time contract changed.")
            result[key] = s
    if set(result) != {
        (o.name, mode) for o in STAGE4_REFERENCE_SCENARIOS for mode in AssessmentMode
    }:
        raise ValueError("Missing or duplicated proton source.")
    return result


def responses(
    by_key: dict[Key, Spectrum1D], tables: ShieldingNormativeTables, shield: float
) -> dict[Key, tuple[float, ...]]:
    """Apply the historical centre-times-width incident rule to six inputs at once."""
    if not by_key:
        raise ValueError("At least one proton source is required.")
    grid = next(iter(by_key.values())).x
    if not shield > 0 or any(s.x != grid for s in by_key.values()):
        raise ValueError("Positive shield and common incident/output nodes required.")
    if any(
        s.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE
        or s.assessment_mode is not key[1]
        or s.location is not SpectrumLocation.ON_ORBIT
        or s.particle is not Particle.PROTON
        for key, s in by_key.items()
    ):
        raise ValueError("Expected mode-matched orbital proton point samples.")
    edges = log_bin_edges_from_centers(grid)
    stop, kernel = tables.proton_al_range, tables.secondary_proton_kernel
    xs = kernel.nonelastic_cross_section
    if xs is None or not kernel.products:
        raise ValueError("A populated MF3/MF6 operator with attenuation is required.")
    optical = secondary._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=xs
    )
    knots = secondary._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop)
    partition = secondary._prepare_exit_depth_partition(
        output_edges_mev=edges,
        thickness_g_cm2=shield,
        stopping_table=stop,
        kernel=kernel,
        options=secondary.DepthCrossingQuadrature(),
    )
    counts = {k: [0.0] * len(grid) for k in by_key}
    for i, e in enumerate(grid):
        if edges[i] < stop.energy_mev[0] or edges[i + 1] > stop.energy_mev[-1]:
            continue  # Exactly the default operator's complete-input-bin support rule.
        if not any(s.y[i] > 0 for s in by_key.values()):
            continue
        response = secondary._single_incident_secondary_response(
            entrance_energy_mev=e,
            output_centers_mev=grid,
            output_edges_mev=edges,
            thickness_g_cm2=shield,
            depth_steps=24,
            survival_integration_steps=64,
            stopping_table=stop,
            kernel=kernel,
            optical_depth_table=optical,
            incident_energy_knots=knots,
            exit_depth_knots_g_cm2=partition.knots_g_cm2,
            reuse_birth_survival_partition=True,
        ).counts
        for k, s in by_key.items():
            amount = s.y[i] * (edges[i + 1] - edges[i])
            if amount:
                for j, yield_per_incident in enumerate(response):
                    counts[k][j] += amount * yield_per_incident
    return {
        k: tuple(c / (b - a) for c, a, b in zip(row, edges, edges[1:], strict=False))
        for k, row in counts.items()
    }


def window_integral(s: Spectrum1D) -> float:
    if s.bin_edges is None:
        if (s.x[0], s.x[-1]) != WINDOW:
            raise ValueError("Unexpected source domain.")
        return point_source_trapezoid_integral(s)
    value = bin_average_fixed_window_metrics(s, *WINDOW)["integrated_window_value"]
    if value is None:
        raise ValueError("Protected detector window is not covered.")
    return value


def compare_bins(a: tuple[float, ...], b: tuple[float, ...]) -> None:
    if len(a) != len(b) or any(
        not isclose(x, y, rel_tol=2e-11, abs_tol=0.0) for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("Factored secondary spectrum disagrees with direct production operator.")


def change(a: float, b: float) -> float | None:
    return None if b == 0.0 else abs(a - b) / b


def run(shields: tuple[float, ...], verify: bool) -> dict[str, object]:
    if not shields or len(set(shields)) != len(shields) or any(x not in SHIELDS for x in shields):
        raise ValueError("Select distinct Stage-4 shields.")
    tables = load_normative_shielding_tables()
    rows = []
    comparisons = []
    direct_checks = []
    previous: dict[tuple[Key, float, str], float] = {}
    for level in LEVELS:
        by_key = sources(level)
        for shield in shields:
            started = perf_counter()
            second = {} if shield == 0 else responses(by_key, tables, shield)
            for k, s in by_key.items():
                # Direct CSDA and direct primary survival. The optional disabled
                # secondary branch is never reported as a computed zero.
                base = calculate_gcr_proton_shielding_spectrum(
                    spectrum=s,
                    tables=tables,
                    thickness_g_cm2=shield,
                    include_secondary_protons=(shield == 0),
                )
                sy = base.secondary.y if shield == 0 else second[k]
                if shield == 0 and (any(sy) or base.total.y != s.y or base.total.x != s.x):
                    raise ValueError("Zero shielding is not an exact identity.")
                if verify and shield > 0 and level == 1 and k == ("GEO", AssessmentMode.CUMULATIVE):
                    direct = calculate_gcr_proton_shielding_spectrum(
                        spectrum=s, tables=tables, thickness_g_cm2=shield
                    )
                    compare_bins(sy, direct.secondary.y)
                    direct_checks.append(
                        {"orbit": k[0], "mode": k[1].value, "level": level, "shield": shield}
                    )
                total_y = tuple(a + b for a, b in zip(base.primary_survived.y, sy, strict=True))
                cols = {
                    "primary": window_integral(base.primary),
                    "primary_survived": window_integral(base.primary_survived),
                    "secondary": window_integral(replace(base.primary, y=sy)),
                    "total": window_integral(replace(base.primary, y=total_y)),
                }
                if not isclose(
                    cols["total"],
                    fsum((cols["secondary"], cols["primary_survived"])),
                    rel_tol=1e-14,
                ):
                    raise ValueError("Component totals differ.")
                rows.append(
                    {
                        "orbit": k[0],
                        "mode": k[1].value,
                        "level": level,
                        "nodes": len(s.x),
                        "shield": shield,
                        "counts_unit": "cm^-2 s^-1" if k[1] is AssessmentMode.PEAK else "cm^-2",
                        **cols,
                    }
                )
                for name, value in cols.items():
                    key = (k, shield, name)
                    if level > 1:
                        comparisons.append(
                            {
                                "orbit": k[0],
                                "mode": k[1].value,
                                "shield": shield,
                                "level": level,
                                "component": name,
                                "relative_to_refined": change(previous[key], value),
                                "both_zero": previous[key] == value == 0.0,
                            }
                        )
                    previous[key] = value
            print(
                f"H level={level} Al={shield:g} {perf_counter() - started:.2f}s",
                file=sys.stderr,
                flush=True,
            )
    return {
        "schema": "radar.stage4.ost-v4-h-density.v1",
        "source_version": OST_GCR_SOURCE_VERSION,
        "fixed_common_window_mev": WINDOW,
        "solar": "OST 2026/5 mean; 60 months; no lag grid guards",
        "orbits": "Stage-4 LEO/GEO/HEO; Kp=3; archived v2 access, minimum 16 days / 10 orbits",
        "default_secondary": "MF3/MF6 centre times log-bin width; 24 depth steps; 64 survival steps",
        "positive_shield_integral": "overlap of bin averages with fixed window, not a tail estimate",
        "hour_or_mission_time_rescaling": False,
        "normative_export_allowed": False,
        "status": "INCOMPLETE",
        "direct_spectrum_checks": direct_checks,
        "rows": rows,
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shield", type=float, action="append", choices=SHIELDS)
    parser.add_argument(
        "--verify-direct",
        action="store_true",
        help="Check all GEO cumulative bins at level 1 for each selected positive shield.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output already exists.")
    report = run(tuple(args.shield) if args.shield else SHIELDS, args.verify_direct)
    if args.output is not None:
        write_new_json_report(args.output, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
