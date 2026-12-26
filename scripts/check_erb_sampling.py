"""Check ERB sampling: current engineering models or the historical OST ladder.

The dense grid is a numerical comparator, not a physical reference. One ERB
source calculation yields both requested statistics, without applying shielding.
Partial contributions retain their numerical differences but cannot pass the
grid test, even if the same unavailable positions happen to cancel.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
from typing import Any

from radar.core.profiles import ERB_PROJECT_PROFILES
from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound
from radar.core.types import AssessmentMode, Particle, RadiationProductKind
from radar.core.units import Unit
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene import IreneErbModel, irene_steps
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel
from radar.erb.model import ErbModelInput, OstErbModel
from radar.erb.refinement import ErbRefinement
from radar.erb.trajectory import ErbTimeTrack, recommended_erb_steps
from radar.pipelines.execution import build_pipeline_source_models
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS, Stage4ReferenceScenario, build_stage4_reference_config,
)
from radar.version import __version__

GRIDS = ((48, 36), (96, 72), (192, 144), (384, 288))
KINDS = (RadiationProductKind.MAXIMUM_FLUX, RadiationProductKind.MISSION_FLUENCE)
SCENARIOS = {scenario.name: scenario for scenario in STAGE4_REFERENCE_SCENARIOS}
Record = dict[str, Any]


def _percent(a: float, b: float) -> float | None:
    if not all(isfinite(v) and v >= 0 for v in (a, b)):
        raise ValueError("Nonfinite or negative spectrum value.")
    if b == 0:
        return None
    change = abs(a - b) / b * 100
    if not isfinite(change):
        raise ValueError("Nonfinite relative change.")
    return change


def compare(coarse: Record, reference: Record) -> Record:
    """Use the second spectrum as denominator; only judge fully covered pairs."""
    x = tuple(reference["x"])
    if (not x or x != tuple(coarse["x"]) or coarse.get("unit") != reference.get("unit")
            or any(not isfinite(e) or e <= 0 for e in x)
            or any(a >= b for a, b in zip(x, x[1:]))):
        raise ValueError("Different energy nodes or units.")
    integral = _percent(coarse["integral"], reference["integral"])
    both_zero, transitions, failed = [], [], []
    largest = worst = None
    for energy, a, b in zip(x, coarse["y"], reference["y"], strict=True):
        change = _percent(a, b)
        if a == b == 0:
            both_zero.append(energy)
            continue
        if a == 0 or b == 0:
            transitions.append(energy)
        if change is None or change >= 1:
            failed.append(energy)
        if change is not None and (largest is None or change > largest):
            largest, worst = change, energy
    verdict = None
    if all(item.get("support_complete") is True for item in (coarse, reference)):
        verdict = integral is not None and integral < 1 and not failed
    return {
        "integral_percent": integral, "max_node_percent": largest, "worst_energy_mev": worst,
        "integral_zero_transition": (coarse["integral"] == 0) != (reference["integral"] == 0),
        "zero_transitions_mev": transitions, "both_zero_mev": both_zero,
        "failed_nodes": len(failed), "failed_energies_mev": failed,
        "below_one_percent": verdict,
    }


def peak_support(model: OstErbModel, locations: list[Any]) -> list[Record]:
    """Expose the actual Appendix A shell limits at every nonzero peak."""
    tables = model._tables()
    channels = [(particle, table, i)
                for particle, table in (("proton", tables.proton_min),
                                        ("electron", tables.electron_max))
                for i in range(len(table.energies_mev))]
    result = []
    for (particle, table, i), location in zip(channels, locations, strict=True):
        if location is None:
            continue
        _, _, l_shell, b = location
        indices = table.bounded_shell_indices(l_shell=l_shell, b_over_b0=b)
        # A missing enclosing triple can be due to too few rows, not just
        # crossing a B/B0 limit. Do not flag unused neighbours at exact L.
        outside = () if indices else table.interpolation_support(
            l_shell=l_shell, b_over_b0=b,
        ).b_over_b0_above_shell_indices
        result.append({
            "particle": particle, "energy_mev": table.energies_mev[i],
            "l_shell": l_shell, "b_over_b0": b, "fully_supported": bool(indices),
            "selected_shells": [table.shells[k].l_shell for k in indices],
            "outside_shells": [
                {"l_shell": table.shells[k].l_shell, "max_b_over_b0": table.shells[k].b_over_b0[-1]}
                for k in outside
            ],
        })
    return result


def _run(model: OstErbModel, inputs: ErbModelInput) -> Record:
    if model.peak_state != "worst":
        raise ValueError("This ladder requires proton MIN and electron MAX peaks.")
    result = model.calculate(inputs)
    details = dict(result.method_metadata)
    fraction = float(details["solar_fraction_max"])
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid ERB solar fraction.")
    support = {}
    for prefix in ("proton", "proton_max", "electron", "electron_max"):
        flag = details.get(f"{prefix}_support_complete")
        if flag not in ("true", "false"):
            raise ValueError(f"Missing or invalid ERB support flag: {prefix}")
        support[prefix] = flag == "true"
    spectra: dict[str, Record] = {}
    for product in result.products:
        if product.kind not in KINDS:
            continue
        s = product.spectrum
        label = f"{s.particle.value} {product.kind.value}"
        if label in spectra:
            raise ValueError(f"Duplicate ERB product: {label}")
        low = s.particle.value
        high = f"{low}_max"
        if product.kind is RadiationProductKind.MAXIMUM_FLUX:
            required = [low if s.particle is Particle.PROTON else high]
        else:
            required = [name for name, weight in ((low, 1 - fraction), (high, fraction))
                        if weight > 0]
        complete = all(support[name] for name in required)
        if model.refinement is not None and product.kind is RadiationProductKind.MISSION_FLUENCE:
            # Peak-only probes must not change the quadrature support verdict.
            complete = dict(s.transformation_chain[0].parameters).get("appendix_e_support") == "covered"
        spectra[label] = {
            "x": s.x, "y": s.y, "unit": s.y_unit.value, "integral": s.integral_conserved(),
            "required_tables": required,
            "support_complete": complete,
        }
        if model.trajectory is not None:
            params = dict(s.transformation_chain[0].parameters)
            intervals = {
                kind: int(params[f"track_{kind}_intervals"])
                for kind in ("full", "partial", "missing")
            }
            total = int(params["track_orbits"]) * int(params["track_steps_per_orbit"])
            if (sum(intervals.values()) != total or min(intervals.values()) < 0
                    or (intervals["full"] == total) != complete):
                raise ValueError("Invalid ERB time coverage.")
            spectra[label]["intervals"] = intervals
    if spectra.keys() != {f"{p.value} {k.value}" for p in (Particle.PROTON, Particle.ELECTRON)
                          for k in KINDS}:
        raise ValueError("Incomplete ERB product roster.")
    # The legacy B/B0 counters describe v3's preferred shells, not the
    # enclosing shells actually used in v4.
    metadata: Record = {
        k: v for k, v in details.items()
        if k.startswith(("adaptive_", "track_")) or k == "solar_fraction_max"
        or (k.startswith(("proton_", "electron_")) and "_bb0_above_" not in k
            and k.endswith(("_samples", "_support_complete")))
    }
    for key in ("adaptive_rounds", "adaptive_peak_M_Omega_rad_L_B_over_B0"):
        if key in metadata:
            metadata[key] = json.loads(metadata[key])
    if "adaptive_peak_M_Omega_rad_L_B_over_B0" in metadata:
        metadata["peak_support"] = peak_support(model, metadata["adaptive_peak_M_Omega_rad_L_B_over_B0"])
    grid = ([int(details["track_orbits"]), int(details["track_steps_per_orbit"])]
            if model.trajectory else [model.anomaly_samples, model.node_samples])
    return {"version": model.version, "grid": grid,
            "spectra": spectra, "metadata": metadata}


def _track_run(job: tuple[str, int, float]) -> Record:
    name, steps, longitude = job
    config = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.CUMULATIVE)
    model = build_pipeline_source_models(config).erb_model
    if not isinstance(model, OstErbModel):
        raise ValueError("Expected an OST ERB model.")
    inputs = ErbModelInput(config, build_calculation_solar_activity(config))
    return _run(replace(model, trajectory=ErbTimeTrack(longitude, steps)), inputs)


def compare_track(coarse: Record, reference: Record) -> Record:
    """Keep the same time-grid pair, varying only the energy integration rule."""
    comparison = compare(coarse, reference)
    bands = [
        integrate_differential_spectrum_finite_upper_bound(
            energies=s["x"], differential_values=s["y"], upper_energy_bound=s["x"][-1],
            context="ERB time track",
        )[0] for s in (coarse, reference)
    ]
    change = _percent(*bands)
    comparison["finite_power_band_percent"] = change
    if comparison["below_one_percent"] is True:
        comparison["below_one_percent"] = change is not None and change < 1
    return comparison


def check_tracks(names: list[str], longitude: float, workers: int) -> Record:
    """Recompute all four products on identical windows at N, 2N and 4N."""
    jobs = [(name, factor * recommended_erb_steps(SCENARIOS[name].orbit), longitude)
            for name in names for factor in (1, 2, 4)]
    if workers == 1:
        results = list(map(_track_run, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(_track_run, jobs))
    cases = {}
    for name in names:
        config = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.CUMULATIVE)
        runs = {str(steps): result for (orbit, steps, _), result in zip(jobs, results, strict=True)
                if orbit == name}
        levels = list(runs)
        comparisons = {
            f"{left}_vs_{right}": {
                key: compare_track(spec, runs[right]["spectra"][key])
                for key, spec in runs[left]["spectra"].items()
            }
            for left, right in zip(levels, levels[1:])
        }
        cases[name] = {"orbit": asdict(config.orbit), "mission": asdict(config.mission),
                       "kp": config.kp, "runs": runs, "comparisons": comparisons}
    return cases


def check_orbit(scenario: Stage4ReferenceScenario, policy: ErbRefinement) -> Record:
    config = build_stage4_reference_config(scenario, AssessmentMode.CUMULATIVE)
    model = build_pipeline_source_models(config).erb_model
    if not isinstance(model, OstErbModel) or model.refinement is not None:
        raise ValueError("Expected the configured uniform OST ERB model.")
    inputs = ErbModelInput(config, build_calculation_solar_activity(config))
    runs = {f"{a}x{n}": _run(replace(model, anomaly_samples=a, node_samples=n), inputs)
            for a, n in GRIDS}
    grids = list(runs)
    runs["adaptive"] = _run(replace(model, refinement=policy), inputs)
    comparisons = {}
    # Compare both candidates against the same dense grid, not just adjacent steps.
    for left, right in [*zip(grids, grids[1:]), (grids[0], grids[-1]), ("adaptive", grids[-1])]:
        a_spectra, b_spectra = runs[left]["spectra"], runs[right]["spectra"]
        comparisons[f"{left}_vs_{right}"] = {
            key: compare(a_spectra[key], b_spectra[key]) for key in a_spectra
        }
    return {"orbit": asdict(config.orbit), "mission": asdict(config.mission), "kp": config.kp,
            "runs": runs, "comparisons": comparisons}


def check_engineering_orbit(
    scenario: Stage4ReferenceScenario, name: str, *, map_scale: int | None = None, peak_rounds: int = 0,
    true_anomaly: bool = False,
) -> Record:
    """Keep energy nodes fixed; refine both map angles or the same IRENE time window."""
    profile = ERB_PROJECT_PROFILES[name]
    # PEAK enables IRENE's extra peak probes. Neither model includes them in its mean.
    config = build_stage4_reference_config(scenario, AssessmentMode.PEAK, profile=profile)
    model = build_pipeline_source_models(config).erb_model
    inputs = ErbModelInput(config, build_calculation_solar_activity(config))
    seconds = config.mission.lifetime_years * ERB_SECONDS_PER_YEAR
    refined: McIlwainAe8Ap8ErbModel | IreneErbModel
    if isinstance(model, McIlwainAe8Ap8ErbModel):
        if map_scale is not None:
            model = replace(model, anomaly_samples=map_scale * GRIDS[0][0],
                            node_samples=map_scale * GRIDS[0][1], peak_rounds=peak_rounds,
                            true_anomaly=true_anomaly)
        elif peak_rounds or true_anomaly:
            raise ValueError("An explicit sampling policy requires --map-scale.")
        refined = replace(model, anomaly_samples=2 * model.anomaly_samples,
                          node_samples=2 * model.node_samples)
    elif isinstance(model, IreneErbModel) and map_scale is None and not peak_rounds and not true_anomaly:
        refined = replace(model, steps_per_orbit=2 * irene_steps(config.orbit))
    else:
        raise ValueError("Expected the selected engineering ERB model.")
    runs: Record = {}
    for level, current in (("base", model), ("double", refined)):
        result = current.calculate(inputs)
        products = {(p.spectrum.particle, p.kind): p.spectrum for p in result.products}
        particles = (Particle.PROTON, Particle.ELECTRON)
        expected = {(p, k) for p in particles for k in (*KINDS, RadiationProductKind.MEAN_FLUX)}
        if products.keys() != expected or len(products) != len(result.products):
            raise ValueError("Incomplete or duplicated ERB product roster.")
        spectra: Record = {}
        for particle in particles:
            mean = products[particle, RadiationProductKind.MEAN_FLUX]
            for kind in KINDS:
                s = products[particle, kind]
                peak = kind is RadiationProductKind.MAXIMUM_FLUX
                if (s.x != mean.x or s.bin_edges != mean.bin_edges
                        or mean.y_unit != Unit.DIFFERENTIAL_FLUX
                        or s.y_unit != (Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE)
                        or s.mission_duration_s != (None if peak else seconds)
                        or (not peak and s.y != tuple(v * seconds for v in mean.y))):
                    raise ValueError("Inconsistent ERB grid, units or mission scaling.")
                params = dict(s.transformation_chain[0].parameters)
                supported = True  # IRENE supplies every flux row, independent of Lm(90°).
                if isinstance(current, McIlwainAe8Ap8ErbModel):
                    supported = (params["radbelt_trace_support"] == "covered"
                                 and params.get("radbelt_map_support") == "regular"
                                 and "radbelt_unavailable_bins_zero_based" not in params
                                 and not any(int(v) for k, v in params.items()
                                             if k.endswith(("_outside_last_row", "_rising_pairs"))))
                spectra[f"{particle.value} {kind.value}"] = {
                    "x": s.x, "y": s.y, "edges": s.bin_edges, "unit": s.y_unit.value,
                    "integral": s.integral_conserved(), "support_complete": supported,
                    "sampling": params, "incomplete_reasons": s.incomplete_reasons,
                }
        runs[level] = {"spectra": spectra, "metadata": dict(result.method_metadata)}
    differences = {}
    for key, a in runs["base"]["spectra"].items():
        b = runs["double"]["spectra"][key]
        if a["edges"] != b["edges"]:
            raise ValueError("Incompatible ERB energy bins.")
        pair = compare(a, b)
        if a["integral"] == b["integral"] == 0:
            pair["below_one_percent"] = None
        differences[key] = pair
    return {"profile": profile.value, "version": model.metadata.version,
            "orbit": asdict(config.orbit), "mission": asdict(config.mission), "kp": config.kp,
            "runs": runs, "comparisons": differences}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--erb-model", type=str.upper, choices=tuple(ERB_PROJECT_PROFILES),
                        action="append", help="Double sampling of a current model before shielding")
    parser.add_argument("--map-scale", type=int, choices=(1, 2, 4, 8),
                        help="Override AE8/AP8 defaults: multiple of the old uniform 48x36 grid")
    parser.add_argument("--peak-rounds", type=int, choices=range(17), default=0,
                        help="Local peak-only halvings for AE8/AP8 (0: uniform grid)")
    parser.add_argument("--true-anomaly", action="store_true", help="AE8/AP8 Kepler cell weights")
    parser.add_argument("--orbit", choices=SCENARIOS, help="Default: all three Stage-4 orbits")
    parser.add_argument("--workers", type=int, default=1, help="Worker count for checks")
    parser.add_argument("--track-longitude-deg", type=float, help=(
        "Check ten consecutive E.1 revolutions at this initial node longitude instead "
        "of the independent anomaly/node grid"
    ))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.workers < 1:
        parser.error("Provide a new output path and a positive worker count.")
    names = [args.orbit] if args.orbit else list(SCENARIOS)
    if (args.peak_rounds or args.true_anomaly) and args.map_scale is None:
        parser.error("Use --map-scale for custom AE8/AP8 sampling.")
    if args.map_scale is not None and args.erb_model != ["AE8/AP8"]:
        parser.error("Map grid settings are only available for AE8/AP8.")
    if args.erb_model:
        if len(args.erb_model) != 1 or args.track_longitude_deg is not None or args.workers != 1:
            parser.error("Choose one model; --track-longitude-deg and --workers are OST only.")
        name = args.erb_model[0]
        write_new_json_report(args.output, {
            "schema": "radar.stage4.engineering_erb_sampling.v1", "radar_version": __version__,
            "status": "INCOMPLETE", "normative_export_allowed": False,
            "metric": "abs(base-double)/double*100; <1% for integral AND all nodes",
            "scope": "on orbit only, fixed energies; no mission or physical qualification",
            "cases": {orbit: check_engineering_orbit(
                SCENARIOS[orbit], name, map_scale=args.map_scale, peak_rounds=args.peak_rounds,
                true_anomaly=args.true_anomaly,
            ) for orbit in names},
        })
        return
    if args.track_longitude_deg is None:
        policy = ErbRefinement(workers=args.workers)
        schema = "radar.stage4.erb_sampling.v2"
        settings = asdict(policy)
        cases = {name: check_orbit(SCENARIOS[name], policy) for name in names}
    else:
        if not isfinite(args.track_longitude_deg):
            parser.error("Provide a finite initial node longitude.")
        longitude = args.track_longitude_deg % 360.0
        schema = "radar.stage4.erb_time_track.v1"
        settings = {
            "initial_node_longitude_deg": longitude, "grid": ["orbits", "steps_per_orbit"],
            "integral_percent": "trapezoid between first and last energy nodes",
            "finite_power_band_percent": "power between positive nodes, linear at zero, no tail",
            "criterion": "all energy nodes and both band integrals; shared zero nodes ignored",
        }
        cases = check_tracks(names, longitude, args.workers)
    write_new_json_report(args.output, {
        "schema": schema, "radar_version": __version__,
        "status": "INCOMPLETE", "normative_export_allowed": False,
        "metric": "abs(left-right)/right*100; strictly <1%; zero denominator is undefined",
        "support_policy": (
            "Appendix E.3; partial contributions are not whole-orbit estimates. "
            "below_one_percent is null if either grid lacks required table support."
        ),
        "policy": settings,
        "cases": cases,
    })


if __name__ == "__main__":
    main()
