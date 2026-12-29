"""True OST source-grid refinement at fixed orbit policy and CATIMA stopping grid.

This diagnostic re-evaluates the source formulae at new nodes. It is not a
physical qualification, orbit-sampling convergence or a proton/ERB transport
acceptance test. All release restrictions and missing ion cases are retained.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
import hashlib
import json
from math import fsum, isfinite, sqrt, ulp
from pathlib import Path
from typing import Any

from radar.core.constants import (
    DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    LEGACY_SEP_PROTON_GRID_MEV as DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV,
)
from radar.core.display_units import seconds_for_mission_years
from radar.core.products import SpectrumProduct
from radar.core.project import CalculationConfig
from radar.core.spectra import ShieldingDescriptor
from radar.core.types import (
    AssessmentMode, LetSpectrumRole, Particle, RadiationSource, SpectrumLocation, SpectrumQuantity,
)
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.gcr.event_grid import (
    EVENT_GRID_POLICY, EVENT_GRID_TRACE_NAME, MAX_EVENT_GRID_CANDIDATES,
    MAX_EVENT_GRID_CANDIDATES_PER_MASS_TO_CHARGE,
    MAX_EVENT_GRID_COORDINATE_EVALUATIONS, MAX_EVENT_GRID_NODES_PER_ION,
    MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS,
)
from radar.gcr.penetration import apply_ost_geomagnetic_penetration_to_gcr_products
from radar.geomagnetic.ost_mission import (
    MISSION_ACCESS_VERSION, MISSION_MLT_NODES, MISSION_STEPS_PER_ORBIT, MONTHLY_ACCESS_POLICY, mission_grid,
)
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.pipelines.catima_hze import CATIMA_ELECTRONIC_LET_PROVENANCE
from radar.pipelines.gcr import _apply_normative_source_domain_contract
from radar.pipelines.sep_source_products import apply_ost_geomagnetic_penetration_to_sep_products
from radar.core.source_mass import source_mass
from radar.sep.model import SepModelInput, ost_sep_required_hze_ions
from radar.shielding.catima_dataset import CatimaHzeDataset, load_catima_hze_dataset
from radar.shielding.catima_hze import transport_catima_primary
from radar.shielding.primary_let import convert_primary_electronic_let
from radar.solar_activity.model import (
    OST_G1_ANNUAL_STEP_MONTHLY_POLICY, build_calculation_solar_activity,
)
from radar.validation.candidate_transport import _source_integral, _source_support
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS, Stage4ReferenceScenario, _runtime_input_hashes,
    build_stage4_reference_config,
)

SCHEMA = "radar.stage4.source-grid-matrix.v1"
SHIELDS = (0., .01, .1, 1., 3., 10.)
LET_THRESHOLDS = (1., 5., 10., 20., 40., 60., 100.)
ORBIT_NESTING_MAX_ULP = 8
GCR_LAG_GRID_STEP = EVENT_GRID_TRACE_NAME
GCR_LAG_GRID_POLICY = EVENT_GRID_POLICY
_QUANTITIES = (SpectrumQuantity.DIFFERENTIAL_FLUENCE,
               SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
               SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX)
_FLAGS = {"status": "INCOMPLETE", "normative_export_allowed": False,
          "physical_accuracy_verified": False, "orbit_sampling_convergence_verified": False,
          "proton_transport_convergence_verified": False, "erb_convergence_verified": False,
          "stage4_complete": False, "production_defaults_changed": False}


def refine_grid(nodes: tuple[float, ...], factor: int) -> tuple[float, ...]:
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError("Only fixed source factors 1, 2 and 4 are supported.")
    if (len(nodes) < 2 or any(not isfinite(x) or x <= 0 for x in nodes)
            or any(a >= b for a, b in zip(nodes, nodes[1:]))):
        raise ValueError("Source nodes must be finite, positive and strictly increasing.")
    result = nodes
    for _ in range({1: 0, 2: 1, 4: 2}[factor]):
        old = result
        result = tuple(v for a, b in zip(old, old[1:]) for v in (a, sqrt(a*b))) + (old[-1],)
        if result[::2] != old or any(a >= b for a, b in zip(result, result[1:])):
            raise ValueError("Geometric midpoint refinement is not representable.")
    return result


def _scenarios(names: tuple[str, ...]) -> tuple[Stage4ReferenceScenario, ...]:
    canonical = {s.name for s in STAGE4_REFERENCE_SCENARIOS}
    if not names or len(set(names)) != len(names) or not set(names) <= canonical:
        raise ValueError("Select unique canonical LEO/GEO/HEO scenarios.")
    return tuple(s for s in STAGE4_REFERENCE_SCENARIOS if s.name in names)


def preflight(
    scenario_names: tuple[str, ...] = ("LEO", "GEO", "HEO"), *, max_level: int = 2,
    max_transport_cases: int = 10000,
    gcr_lag_boundary_grid: bool = False,
) -> dict[str, Any]:
    """Bound the fixed matrix before loading sources, native data or orbit samples."""
    scenarios = _scenarios(scenario_names)
    if type(gcr_lag_boundary_grid) is not bool:
        raise ValueError("The GCR lag-boundary grid switch must be an explicit bool.")
    if type(max_level) is not int or max_level not in (2, 4):
        raise ValueError("The fixed refinement ceiling must be 2 or 4.")
    if type(max_transport_cases) is not int or max_transport_cases < 1:
        raise ValueError("A positive integer transport-case budget is required.")
    levels = (1, 2) if max_level == 2 else (1, 2, 4)
    count = len(scenarios) * len(levels) * 2 * len(SHIELDS) * (91 + 24)
    if count > max_transport_cases:
        raise ValueError(f"Requested {count} HZE cases exceed budget {max_transport_cases}.")
    orbit_rows = []
    for scenario in scenarios:
        duration = seconds_for_mission_years(5)
        step, samples, last = mission_grid(scenario.orbit, duration, MISSION_STEPS_PER_ORBIT)
        orbit_rows.append({"scenario": scenario.name, "sample_count_per_build": samples,
                           "orbit_mlt_states_per_build": samples*MISSION_MLT_NODES,
                           "actual_step_s": step, "window_s": duration, "last_cell_s": last,
                           "source_builds_per_level": 2})
    plan: dict[str, Any] = {"levels": list(levels), "scenario_names": [s.name for s in scenarios],
            "requested_hze_case_count": count, "max_transport_cases": max_transport_cases,
            "predicted_missing_hze_case_count": len(scenarios)*len(levels)*2*len(SHIELDS)*7,
            "source_nodes": {str(n): {
                "gcr": len(refine_grid(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, n)),
                "sep_hze": len(refine_grid(DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, n)),
                "sep_proton": len(refine_grid(DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV, n)),
            } for n in levels},
            "finite_point_source_domains": {
                name: [nodes[0], nodes[-1]] for name, nodes in (
                    ("gcr_mev_per_source_a", DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON),
                    ("sep_hze_mev_per_source_a", DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON),
                    ("sep_proton_mev", DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV))},
            "orbits": orbit_rows,
            "orbit_policy": {"scope": {"sep": "full_mission_fixed_source", "gcr": "full_mission_monthly"},
                             "gcr_access": MONTHLY_ACCESS_POLICY, "steps_per_orbit": MISSION_STEPS_PER_ORBIT,
                             "mlt_sample_count": MISSION_MLT_NODES, "raan_deg": 0.,
                             "start_sample_index": 0, "kp": 3, "apply_disturbance": True},
            "assessment_modes": ["peak", "cumulative"],
            "stopping_points_per_decade": 100, "stopping_grid_refined": False}
    if gcr_lag_boundary_grid:
        plan["gcr_lag_boundary_grid"] = True
        plan["gcr_lag_grid_policy"] = GCR_LAG_GRID_POLICY
        plan["gcr_lag_grid_node_bounds"] = {
            "scope": "conservative upper bounds; actual per-ion counts follow source evaluation",
            "ions_including_proton_and_zero_model_species": 92,
            "mission_months": 60,
            "max_annual_candidates_all_unique_ratios_per_level": MAX_EVENT_GRID_CANDIDATES,
            "max_annual_candidates_per_literal_mass_to_charge": MAX_EVENT_GRID_CANDIDATES_PER_MASS_TO_CHARGE,
            "max_coordinate_evaluations_per_level": MAX_EVENT_GRID_COORDINATE_EVALUATIONS,
            "max_final_nodes_per_ion": MAX_EVENT_GRID_NODES_PER_ION,
            "source_nodes_above_are_base_nodes_not_augmented_nodes": True,
            "max_node_month_evaluations_per_level": MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS,
            "max_node_month_evaluations_all_levels": len(levels)*MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS,
        }
    return plan


def _pins() -> dict[str, str]:
    """Hash the loaded package, retaining the v1 report's checkout-relative keys."""
    hashes = _runtime_input_hashes()
    required = {"radar/validation/source_grid_matrix.py", "radar/data/normative/index.json"}
    if not required.issubset(hashes):
        raise RuntimeError("Cannot pin source-grid implementation and normative inputs.")
    return {f"src/{name}": digest for name, digest in hashes.items()}


def _source_products(level: int, *, gcr_lag_boundary_grid: bool = False) -> tuple[SpectrumProduct, ...]:
    config = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.PEAK)
    sep, gcr, _ = source_model_instances_for_pipeline_config(
        config,
        sep_energy_grid_mev=refine_grid(DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV, level),
        sep_hze_energy_grid_mev_per_nucleon=refine_grid(
            DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, level),
        gcr_energy_grid_mev_per_nucleon=refine_grid(
            DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, level),
    )
    if gcr_lag_boundary_grid:
        if not isinstance(gcr, OstGcrModel):
            raise ValueError("Lag-boundary refinement requires the actual OST GCR model.")
        gcr = replace(gcr, lag_boundary_grid=True)
    solar = build_calculation_solar_activity(config)
    gcr_result = gcr.calculate(GcrModelInput(config.mission, solar))
    gcr_result, _ = _apply_normative_source_domain_contract(
        gcr_result, model_family=gcr.metadata.model_family)
    sep_result = sep.calculate(SepModelInput(config.mission))
    return (*gcr_result.products, *sep_result.products)


def _selected(products: tuple[SpectrumProduct, ...]) -> tuple[SpectrumProduct, ...]:
    return tuple(p for p in products if p.spectrum.quantity in _QUANTITIES
                 and p.spectrum.assessment_mode in (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE)
                 and p.spectrum.particle in (Particle.HZE, Particle.PROTON))


def _key(product: SpectrumProduct) -> str:
    s = product.spectrum
    if s.species is None or s.species.is_aggregate or s.species.atomic_number is None or s.assessment_mode is None:
        raise ValueError("Individual explicit source identities are required.")
    return f"{s.source.value}:{s.assessment_mode.value}:{s.species.atomic_number}"


def _index(products: tuple[SpectrumProduct, ...]) -> dict[str, SpectrumProduct]:
    result = {_key(p): p for p in products}
    if len(result) != len(products):
        raise ValueError("Duplicate source product identity.")
    return result


def _assert_roster(products: tuple[SpectrumProduct, ...]) -> None:
    expected_sep = {1, *(z for z, _ in ost_sep_required_hze_ions())}
    if len(products) != 2 * (92 + len(expected_sep)):
        raise ValueError("The complete GCR/SEP two-mode roster is required without extra products.")
    for source, expected in ((RadiationSource.GCR, set(range(1, 93))),
                             (RadiationSource.SEP, expected_sep)):
        for mode in (AssessmentMode.PEAK, AssessmentMode.CUMULATIVE):
            subset = [p for p in products if p.spectrum.source is source and p.spectrum.assessment_mode is mode]
            present = {p.spectrum.species.atomic_number for p in subset if p.spectrum.species is not None}
            if present != expected or len(subset) != len(expected):
                raise ValueError(f"Incomplete or duplicated {source.value}/{mode.value} source roster.")
    _index(products)
    for p in products:
        violations = tuple(v for v in p.production_contract_violations()
                           if v != "incomplete spectra cannot be released as production results")
        if violations:
            raise ValueError(f"Invalid source contract: {violations}")


def _on_orbit(
    products: tuple[SpectrumProduct, ...], config: CalculationConfig,
) -> tuple[tuple[SpectrumProduct, ...], dict[str, Any]]:
    output: list[SpectrumProduct] = []
    traces = {}
    for source, apply in (
        (RadiationSource.GCR, apply_ost_geomagnetic_penetration_to_gcr_products),
        (RadiationSource.SEP, apply_ost_geomagnetic_penetration_to_sep_products),
    ):
        selected = tuple(p for p in products if p.spectrum.source is source)
        result = apply(config=config, products=selected)
        output.extend(_selected(result.products))
        traces[source.value] = asdict(result.penetration)
    return tuple(output), traces


def nesting_check(
    previous: tuple[SpectrumProduct, ...], refined: tuple[SpectrumProduct, ...], *, orbital: bool,
    gcr_lag_boundary_grid: bool = False, previous_level: int | None = None,
    refined_level: int | None = None,
) -> dict[str, Any]:
    if not previous or not refined:
        raise ValueError("Source nesting requires nonempty inventories.")
    a, b = _index(previous), _index(refined)
    if a.keys() != b.keys():
        raise ValueError("Source identities changed during refinement.")
    if type(gcr_lag_boundary_grid) is not bool:
        raise ValueError("The GCR lag-boundary grid switch must be an explicit bool.")
    if gcr_lag_boundary_grid and (type(previous_level) is not int or type(refined_level) is not int
            or (previous_level, refined_level) not in ((1, 2), (2, 4))):
        raise ValueError("Lag-grid nesting requires consecutive fixed base levels 1, 2 or 4.")
    max_ulp = max_abs = max_rel = 0.
    checked = 0
    for key in a:
        if a[key].kind is not b[key].kind:
            raise ValueError("Product kind changed during source refinement.")
        old, new = a[key].spectrum, b[key].spectrum
        if gcr_lag_boundary_grid and old.source is RadiationSource.GCR:
            assert previous_level is not None and refined_level is not None
            old_info = _gcr_event_grid_info(a[key], previous_level)
            new_info = _gcr_event_grid_info(b[key], refined_level)
            invariant = ("guard_grid_sha256", "annual_crossing_event_count",
                         "annual_crossing_candidate_count", "literal_source_mass_to_charge",
                         "source_timeline_policy", "source_month_count", "policy",
                         "non_adjacent_bracket_count", "max_bracket_relative_width",
                         "floating_guard_policy")
            if any(old_info[name] != new_info[name] for name in invariant):
                raise ValueError("GCR lag-boundary guards or source policy changed during refinement.")
            base = refine_grid(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, refined_level)
            if new.x != tuple(sorted(set(base) | set(old.x))):
                raise ValueError("Refined GCR nodes must be refined base union unchanged lag guards.")
            positions = {node: i for i, node in enumerate(new.x)}
            common_values = tuple(new.y[positions[node]] for node in old.x)
        else:
            if new.x[::2] != old.x or len(new.x) != 2*len(old.x)-1:
                raise ValueError("Refined energy nodes do not exactly retain their predecessors.")
            common_values = new.y[::2]
        for field in ("x_unit", "y_unit", "quantity", "particle", "source", "axis_kind",
                      "angular_basis", "temporal_basis", "species", "assessment_mode",
                      "mission_duration_s", "location", "model_reference"):
            if getattr(old, field) != getattr(new, field):
                raise ValueError(f"Physical source metadata changed: {field}.")
        if old.particle is Particle.HZE and source_mass(old) != source_mass(new):
            raise ValueError("Literal source A changed during refinement.")
        for x, y in zip(old.y, common_values, strict=True):
            delta = abs(x-y)
            units = delta / max(ulp(x), ulp(y))
            if delta and (not orbital or units > ORBIT_NESTING_MAX_ULP):
                raise ValueError(f"Old source ordinate changed at {key}: {units:g} ULP (orbital={orbital}).")
            max_ulp, max_abs = max(max_ulp, units), max(max_abs, delta)
            if x > 0:
                max_rel = max(max_rel, delta/x)
            checked += 1
    return {"old_nodes_checked": checked, "max_ulp_difference": max_ulp,
            "max_absolute_difference": max_abs, "max_relative_to_positive_old": max_rel,
            "allowed_ulp": ORBIT_NESTING_MAX_ULP if orbital else 0,
            "exact_ordinate_identity": max_abs == 0.}


def _node_hash(nodes: tuple[float, ...]) -> str:
    return hashlib.sha256(json.dumps(list(nodes), separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _gcr_event_grid_info(product: SpectrumProduct, level: int) -> dict[str, str]:
    """Authenticate the actual grid against its complete explicit guard trace."""
    spectrum = product.spectrum
    steps = [s for s in spectrum.transformation_chain if s.name == GCR_LAG_GRID_STEP]
    if not steps or any(s.version != "1" or s.parameters != steps[0].parameters for s in steps):
        raise ValueError("A consistent explicit GCR lag-boundary grid trace is required.")
    params = dict(steps[0].parameters)
    if len(params) != len(steps[0].parameters):
        raise ValueError("Duplicate GCR lag-boundary grid trace parameters.")
    base = refine_grid(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, level)
    try:
        raw: Any = json.loads(params["guard_energies_mev_per_nucleon"])
        if (not isinstance(raw, list) or any(type(x) not in (int, float) or not isfinite(x)
                or not base[0] <= x <= base[-1] for x in raw)
                or any(a >= b for a, b in zip(raw, raw[1:]))):
            raise ValueError("Invalid GCR guard energy trace.")
        guards = tuple(float(x) for x in raw)
        expected = tuple(sorted(set(base) | set(guards)))
        events = int(params["annual_crossing_event_count"])
        candidates = int(params["annual_crossing_candidate_count"])
        guard_width = float(params["max_bracket_relative_width"])
        assert spectrum.species is not None and spectrum.species.atomic_number is not None
        mass_to_charge = source_mass(spectrum) / spectrum.species.atomic_number
        valid = (
            spectrum.x == expected and params["policy"] == GCR_LAG_GRID_POLICY
            and params["source_timeline_policy"] == OST_G1_ANNUAL_STEP_MONTHLY_POLICY
            and params["source_month_count"] == "60"
            and float(params["literal_source_mass_to_charge"]) == mass_to_charge
            and params["base_grid_sha256"] == _node_hash(base)
            and params["guard_grid_sha256"] == _node_hash(guards)
            and int(params["base_node_count"]) == len(base)
            and int(params["final_node_count"]) == len(expected)
            and int(params["inserted_guard_node_count"]) == len(expected)-len(base)
            and int(params["guard_node_count"]) == len(guards)
            and params["solar_timeline_changed"] == "false"
            and params["source_formula_re_evaluation"] == "every_month_at_every_union_node"
            and 0 <= events <= candidates <= MAX_EVENT_GRID_CANDIDATES_PER_MASS_TO_CHARGE
            and 0 <= int(params["non_adjacent_bracket_count"]) <= events
            and isfinite(guard_width) and guard_width >= 0
            and len(guards) <= 2*events and len(expected) <= MAX_EVENT_GRID_NODES_PER_ION
        )
    except (KeyError, TypeError, OverflowError, AssertionError) as exc:
        raise ValueError("Malformed GCR lag-boundary grid metadata.") from exc
    if not valid:
        raise ValueError("Actual GCR event grid differs from its fixed base/guard policy.")
    return params


def _event_node_inventory(products: tuple[SpectrumProduct, ...], level: int) -> dict[str, Any]:
    """Record actual source-node work, without treating zero sources as missing."""
    if not products:
        raise ValueError("Actual source-node inventory must not be empty.")
    counts = {}
    gcr_nodes: dict[int, tuple[float, ...]] = {}
    candidates_by_ratio: dict[float, tuple[int, str]] = {}
    guard_widths: list[float] = []
    for product in products:
        if product.spectrum.source is RadiationSource.GCR:
            info = _gcr_event_grid_info(product, level)
            species = product.spectrum.species
            assert species is not None and species.atomic_number is not None
            z = species.atomic_number
            if z in gcr_nodes and gcr_nodes[z] != product.spectrum.x:
                raise ValueError("Both GCR assessment modes must share the same actual source grid.")
            gcr_nodes[z] = product.spectrum.x
            ratio = float(info["literal_source_mass_to_charge"])
            descriptor = (int(info["annual_crossing_candidate_count"]), info["guard_grid_sha256"])
            if ratio in candidates_by_ratio and candidates_by_ratio[ratio] != descriptor:
                raise ValueError("Equal literal A/Z requires the same whole-mission lag guards.")
            candidates_by_ratio[ratio] = descriptor
            guard_widths.append(float(info["max_bracket_relative_width"]))
        counts[_key(product)] = len(product.spectrum.x)
    source_points = 60*sum(map(len, gcr_nodes.values()))
    candidates = sum(row[0] for row in candidates_by_ratio.values())
    if source_points > MAX_EVENT_GRID_SOURCE_POINT_EVALUATIONS or candidates > MAX_EVENT_GRID_CANDIDATES:
        raise ValueError("Actual GCR source grid exceeds the global preflight budget.")
    return {"per_product": counts, "gcr_source_node_month_evaluations": source_points,
            "gcr_max_bracket_relative_width": max(guard_widths, default=0.),
            "gcr_unique_mass_to_charge_count": len(candidates_by_ratio),
            "gcr_annual_crossing_candidates_unique_ratios": candidates, "by_source": {
        source.value: {"product_count": len(values), "node_count_sum": sum(values),
                       "min_node_count": min(values), "max_node_count": max(values)}
        for source in (RadiationSource.GCR, RadiationSource.SEP)
        if (values := [count for key, count in counts.items() if key.startswith(source.value+":")])
    }}


def _expected_orbit_parameters(row: dict[str, Any], source: str) -> dict[str, str]:
    if source not in ("sep", "gcr"):
        raise ValueError("Unexpected orbit source.")
    parameters = {"requested_steps_per_orbit": str(MISSION_STEPS_PER_ORBIT),
            "mlt_sample_count": str(MISSION_MLT_NODES), "initial_raan_deg": "0",
            "orbit_start_sample_index": "0", "orbit_window_scope": "full_mission_fixed_source",
            "orbit_start_time_s": "0", "orbit_end_time_s": f"{row['window_s']:.17g}",
            "averaging": "weighted_mean_of_pointwise_access", "local_time_normative_qualified": "false",
            "orbit_sampling_version": MISSION_ACCESS_VERSION, "shadow_model": "opaque_sphere_geometric",
            "orbit_quadrature": "left_cells_clipped_to_duration",
            "orbit_last_cell_s": f"{row['last_cell_s']:.17g}",
            "orbit_sample_count": str(row["sample_count_per_build"]),
            "actual_step_s": f"{row['actual_step_s']:.17g}",
            "orbit_window_s": f"{row['window_s']:.17g}",
            "orbit_sampling_capped": "false", "mlt_policy": "uniform_ensemble",
            "sample_weight_policy": "elapsed_seconds", "cutoff_condition": "R>Rc_star"}
    if source == "gcr":
        parameters.update(
            orbit_window_scope="full_mission_monthly", source_access_policy=MONTHLY_ACCESS_POLICY,
            source_bin_count="60", source_bin_seconds="2629800", kp_policy="constant_scenario",
            boundary_cell="split_elapsed_seconds_keep_global_phase",
        )
    return parameters


def _assert_orbit_policy(
    traces: dict[str, Any], row: dict[str, Any], previous: dict[str, Any] | None,
) -> None:
    if set(traces) != {"gcr", "sep"}:
        raise ValueError("Both production orbit operator traces are required.")
    for source, trace in traces.items():
        parameters = dict(trace["parameters"])
        expected = _expected_orbit_parameters(row, source)
        if trace["kp"] != 3 or any(parameters.get(k) != v for k, v in expected.items()):
            raise ValueError("Actual orbit sampling policy differs from the fixed preflight.")
        if previous is not None:
            old = previous[source]
            if (dict(old["parameters"]) != parameters or any(old[key] != trace[key] for key in
                    ("model", "model_version", "kp", "incomplete_reasons"))):
                raise ValueError("Orbit sampling/model policy changed during source refinement.")


def _integral(product: SpectrumProduct) -> float:
    return _source_integral(product.spectrum, *_source_support(product.spectrum))


def _source_rows(products: tuple[SpectrumProduct, ...]) -> list[dict[str, Any]]:
    return [{"key": _key(p), "integral": _integral(p),
             "integral_unit": "cm^-2 s^-1" if p.spectrum.assessment_mode is AssessmentMode.PEAK else "cm^-2",
             # Export the selected statistic, not the shared transient monthly arrays.
             "product": asdict(SpectrumProduct(p.kind, p.spectrum, p.label))}
            for p in sorted(products, key=_key)]


def compare_value(old: float, new: float, previous_input: float) -> dict[str, Any]:
    if any(not isfinite(v) or v < 0 for v in (old, new, previous_input)):
        raise ValueError("Convergence values and denominator must be finite and nonnegative.")
    absolute = abs(new-old)
    relative = absolute / new if new > 0 else None
    status = ("positive_to_zero" if old > 0 and new == 0 else
              "zero_to_positive" if old == 0 and new > 0 else
              "both_zero" if old == new == 0 else "positive_reference")
    return {"previous_value": old, "refined_value": new, "signed_difference": new-old,
            "absolute_relative_to_previous_positive": absolute / old if old > 0 else None,
            "absolute_relative_to_refined_positive": relative,
            "absolute_relative_to_previous_input": absolute/previous_input if previous_input > 0 else None,
            "zero_status": status,
            "strictly_below_one_percent": (None if old == new == 0 else
                                           relative is not None and relative < .01)}


def _hze_metrics(product: SpectrumProduct, dataset: CatimaHzeDataset, shield: float) -> dict[str, Any]:
    s = product.spectrum
    assert s.species is not None and s.species.atomic_number is not None
    table = dataset.tables_by_z.get(s.species.atomic_number)
    if table is None:
        return {"status": "INCOMPLETE", "missing_pair": True, "values": None,
                "source_integral": _integral(product), "source_exactly_zero_on_declared_grid": not any(s.y),
                "reasons": [*s.incomplete_reasons, "Missing CATIMA Al/Si pair; no zero fill or fallback."]}
    transport = transport_catima_primary(s, table, shield, source_mass_parameter_u=source_mass(s))
    upper = 2 * max(100., max(table.si_electronic_let))
    edges = (0., *LET_THRESHOLDS, upper)
    let = convert_primary_electronic_let(transport, let_edges=edges,
                                         provenance=CATIMA_ELECTRONIC_LET_PROVENANCE)
    counts = tuple(y*(b-a) for y, a, b in zip(let.spectrum.y, edges, edges[1:]))
    metrics = {name: getattr(transport.ledger, name) for name in (
        "source_integral", "supported_exit_integral", "represented_integral",
        "outside_al_domain_integral", "unresolved_low_residual_integral",
        "below_output_window_integral", "above_output_window_integral")}
    metrics.update(mapped_let_integral=let.ledger.mapped_integral,
                   outside_si_domain_integral=let.ledger.outside_si_domain_integral)
    metrics.update({f"let_ge_{t:g}": fsum(counts[i+1:]) for i, t in enumerate(LET_THRESHOLDS)})
    if shield == 0:
        identity = ("x", "y", "bin_edges", "ordinate_basis", "x_unit", "y_unit", "axis_kind", "quantity")
        if any(getattr(transport.spectrum, k) != getattr(s, k) for k in identity):
            raise ValueError("Zero-shield energy identity failed.")
    for spectrum in (transport.spectrum, let.spectrum):
        fixed = ("source", "particle", "species", "angular_basis", "temporal_basis",
                 "assessment_mode", "mission_duration_s")
        if (spectrum.location is not SpectrumLocation.BEHIND_SHIELD
                or spectrum.shielding != ShieldingDescriptor("Al", shield)
                or any(getattr(spectrum, k) != getattr(s, k) for k in fixed)
                or not set(s.incomplete_reasons).issubset(spectrum.incomplete_reasons)):
            raise ValueError("CATIMA transport metadata or source limitations changed.")
    if (s.particle is not Particle.HZE or let.spectrum.let_role is not LetSpectrumRole.HZE_SPECIES
            or let.ledger.below_let_window_integral or let.ledger.above_let_window_integral
            or abs(fsum(counts) - let.ledger.mapped_integral) > 1e-12 * let.ledger.mapped_integral):
        raise ValueError("Full-window HZE LET histogram does not preserve the mapped measure.")
    return {"status": "INCOMPLETE", "missing_pair": False, "values": metrics,
            "energy_balance_residual": transport.ledger.balance_residual,
            "let_balance_residual": let.ledger.balance_residual,
            "zero_energy_identity": True if shield == 0 else None,
            "metadata_verified": True,
            "source_mass_parameter_u": source_mass(s), "dataset_ref": table.dataset_ref,
            "reasons": list(dict.fromkeys((*transport.spectrum.incomplete_reasons,
                                           *let.spectrum.incomplete_reasons)))}


def _comparisons(
    coarse: list[dict[str, Any]], fine: list[dict[str, Any]], identity_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row[name] for name in identity_fields)
    a, b = {key(r): r for r in coarse}, {key(r): r for r in fine}
    if len(a) != len(coarse) or len(b) != len(fine) or a.keys() != b.keys():
        raise ValueError("Comparison inventories must match exactly without duplicates.")
    rows = []
    for identity, old in a.items():
        new = b[identity]
        if old["values"] is None or new["values"] is None:
            if (old["values"] is None) != (new["values"] is None):
                raise ValueError("Transport data availability changed during source refinement.")
            comparisons = None
        else:
            if old["values"].keys() != new["values"].keys():
                raise ValueError("Compared metric inventory changed.")
            denominator = old["values"]["source_integral"]
            comparisons = {name: compare_value(value, new["values"][name], denominator)
                           for name, value in old["values"].items()}
        rows.append({**dict(zip(identity_fields, identity, strict=True)), "metrics": comparisons})
    return rows


def _aggregates(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for mode in ("peak", "cumulative"):
        for source in ("gcr", "sep", "gcr_plus_sep"):
            for shield in SHIELDS:
                group = [c for c in cases if c["mode"] == mode and c["shield_g_cm2"] == shield
                         and (source == "gcr_plus_sep" or c["source"] == source)]
                supported = [c for c in group if c["values"] is not None]
                values = ({name: fsum(c["values"][name] for c in supported)
                           for name in supported[0]["values"]} if supported else None)
                missing_input = fsum(c["source_integral"] for c in group if c["values"] is None)
                full_input = missing_input + fsum(c["values"]["source_integral"] for c in supported)
                if values is not None:
                    values["source_integral"] = full_input
                    values["missing_pair_input_integral"] = missing_input
                rows.append({"mode": mode, "source": source, "shield_g_cm2": shield,
                             "values": values, "requested_ion_count": len(group),
                             "supported_ion_count": len(supported),
                             "missing_ions": [c["z"] for c in group if c["values"] is None],
                             "input_integral_all_requested": full_input,
                             "source_integral_scope": "all_requested_ions",
                             "transport_metric_scope": "available_pairs_only",
                             "integral_unit": "cm^-2 s^-1" if mode == "peak" else "cm^-2",
                             "status": "INCOMPLETE"})
    return rows


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    defined, worst = [], None
    transitions: Counter[str] = Counter()
    for row in rows:
        if row["metrics"] is None:
            continue
        for quantity, metric in row["metrics"].items():
            transitions[metric["zero_status"]] += 1
            value = metric["absolute_relative_to_refined_positive"]
            if value is not None:
                defined.append(value)
                if worst is None or value > worst["absolute_relative_to_refined_positive"]:
                    worst = {**{k: v for k, v in row.items() if k != "metrics"},
                             "quantity": quantity, **metric}
    return {"defined_metric_count": len(defined), "at_or_above_one_percent": sum(v >= .01 for v in defined),
            "zero_status_counts": dict(transitions), "worst_refined_positive": worst,
            "all_defined_metrics_strictly_below_one_percent": bool(defined) and all(v < .01 for v in defined),
            "all_comparable_nonzero_metrics_pass": (bool(defined) and all(v < .01 for v in defined)
                                                     and transitions["positive_to_zero"] == 0
                                                     and transitions["zero_to_positive"] == 0),
            "missing_case_count": sum(r["metrics"] is None for r in rows),
            "normative_export_allowed": False}


def _group_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {
        "source_input_integral": {"source_integral"},
        "supported_primary_exit_integral": {"supported_exit_integral"},
        "represented_energy_and_let_integrals": {"represented_integral", "mapped_let_integral"},
        "let_threshold_integrals": {f"let_ge_{t:g}" for t in LET_THRESHOLDS},
        "unresolved_and_support_bookkeeping": {
            "outside_al_domain_integral", "unresolved_low_residual_integral",
            "below_output_window_integral", "above_output_window_integral", "outside_si_domain_integral",
            "missing_pair_input_integral"},
    }
    return {name: _summary([{**row, "metrics": None if row["metrics"] is None else
                            {k: v for k, v in row["metrics"].items() if k in selected}}
                           for row in rows]) for name, selected in groups.items()}


def run_source_grid_matrix(
    bundle: Path, expected_sha256: str, *, scenario_names: tuple[str, ...] = ("LEO", "GEO", "HEO"),
    max_level: int = 2, max_transport_cases: int = 10000,
    progress: Callable[[str], None] | None = None,
    gcr_lag_boundary_grid: bool = False,
) -> dict[str, Any]:
    plan = preflight(scenario_names, max_level=max_level, max_transport_cases=max_transport_cases,
                     gcr_lag_boundary_grid=gcr_lag_boundary_grid)
    say = progress or (lambda _: None)
    before = _pins()
    dataset = load_catima_hze_dataset(bundle, expected_sha256=expected_sha256)
    if dataset.manifest.get("points_per_decade") != 100:
        raise ValueError("Source refinement must hold the declared 100-point stopping grid fixed.")
    sources: dict[int, tuple[SpectrumProduct, ...]] = {}
    selected: dict[int, tuple[SpectrumProduct, ...]] = {}
    external = []
    previous = None
    for level in plan["levels"]:
        say(f"Re-evaluating actual OST sources at factor {level}")
        sources[level] = (_source_products(level, gcr_lag_boundary_grid=True)
                          if gcr_lag_boundary_grid else _source_products(level))
        selected[level] = _selected(sources[level])
        _assert_roster(selected[level])
        extra = ({"actual_source_nodes": _event_node_inventory(selected[level], level)}
                 if gcr_lag_boundary_grid else {})
        check: dict[str, Any] | None = (None if previous is None else
            nesting_check(selected[previous], selected[level], orbital=False,
                          gcr_lag_boundary_grid=gcr_lag_boundary_grid,
                          previous_level=previous, refined_level=level))
        external.append({"level": level, "nesting": check, "sources": _source_rows(selected[level]), **extra})
        previous = level
    scenarios = []
    all_comparisons: list[dict[str, Any]] = []
    for scenario in _scenarios(scenario_names):
        config = build_stage4_reference_config(scenario, AssessmentMode.PEAK)
        levels: list[dict[str, Any]] = []
        previous_orbit = None
        previous_orbit_level = None
        previous_trace = None
        orbit_plan = next(row for row in plan["orbits"] if row["scenario"] == scenario.name)
        orbit_states: list[tuple[int, tuple[SpectrumProduct, ...], dict[str, Any], dict[str, Any] | None]] = []
        for level in plan["levels"]:
            say(f"{scenario.name}: source factor {level}, production orbit access")
            products, trace = _on_orbit(sources[level], config)
            _assert_orbit_policy(trace, orbit_plan, previous_trace)
            previous_trace = trace
            _assert_roster(products)
            if gcr_lag_boundary_grid:
                _event_node_inventory(products, level)
            check = None if previous_orbit is None else nesting_check(previous_orbit, products, orbital=True,
                gcr_lag_boundary_grid=gcr_lag_boundary_grid,
                previous_level=previous_orbit_level, refined_level=level)
            previous_orbit = products
            previous_orbit_level = level
            orbit_states.append((level, products, trace, check))
        # Validate all common orbit nodes before any shield/LET work for this orbit.
        for level, products, trace, check in orbit_states:
            cases = []
            for shield in SHIELDS:
                say(f"{scenario.name}: source factor {level}, Al {shield:g} g/cm2")
                for p in products:
                    if p.spectrum.particle is not Particle.HZE:
                        continue
                    assert p.spectrum.assessment_mode is not None and p.spectrum.species is not None
                    cases.append({"key": _key(p), "mode": p.spectrum.assessment_mode.value,
                                  "source": p.spectrum.source.value, "z": p.spectrum.species.atomic_number,
                                  "integral_unit": "cm^-2 s^-1" if p.spectrum.assessment_mode is AssessmentMode.PEAK else "cm^-2",
                                  "shield_g_cm2": shield, **_hze_metrics(p, dataset, shield)})
            extra = ({"actual_source_nodes": _event_node_inventory(products, level)}
                     if gcr_lag_boundary_grid else {})
            levels.append({"level": level, "on_orbit_sources": _source_rows(products), **extra,
                           "orbit_operators": trace, "nesting": check, "hze_cases": cases,
                           "hze_aggregates": _aggregates(cases)})
        comparisons = []
        for low, high in zip(levels, levels[1:]):
            source_changes: list[dict[str, Any]] = []
            for stage, a, b in (
                ("external", external[plan["levels"].index(low["level"])]["sources"],
                 external[plan["levels"].index(high["level"])]["sources"]),
                ("on_orbit", low["on_orbit_sources"], high["on_orbit_sources"]),
            ):
                left = [{"key": r["key"], "values": {"source_integral": r["integral"]}} for r in a]
                right = [{"key": r["key"], "values": {"source_integral": r["integral"]}} for r in b]
                source_changes.extend({"stage": stage, **row} for row in _comparisons(left, right, ("key",)))
            ion_changes = _comparisons(low["hze_cases"], high["hze_cases"], ("key", "shield_g_cm2"))
            aggregates = _comparisons(low["hze_aggregates"], high["hze_aggregates"],
                                      ("mode", "source", "shield_g_cm2"))
            comparisons.append({"from_level": low["level"], "to_level": high["level"],
                                "source_integrals": source_changes, "hze_ions": ion_changes,
                                "hze_aggregates": aggregates,
                                "source_summary": _summary(source_changes),
                                "source_stage_summaries": {
                                    stage: _summary([r for r in source_changes if r["stage"] == stage])
                                    for stage in ("external", "on_orbit")},
                                "hze_ion_summary": _summary(ion_changes),
                                "hze_aggregate_summary": _summary(aggregates),
                                "hze_ion_metric_groups": _group_summaries(ion_changes),
                                "hze_aggregate_metric_groups": _group_summaries(aggregates)})
            all_comparisons.extend({"scenario": scenario.name, "from_level": low["level"],
                                    "to_level": high["level"], **row} for row in ion_changes)
        scenarios.append({"scenario": scenario.name, "config": asdict(config),
                          "config_role": "shared_orbit_and_mission_template_both_source_modes_retained",
                          "levels": levels, "comparisons": comparisons})
    if before != _pins() or hashlib.sha256(bundle.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Code, source data or stopping bundle changed during calculation.")
    event_policy = ({"gcr_lag_boundary_grid": True, "gcr_lag_grid_policy": GCR_LAG_GRID_POLICY,
                     "lag_guard_refinement": "hold_guards_fixed_refine_base_grid_only"}
                    if gcr_lag_boundary_grid else {})
    return {"schema_version": SCHEMA, **_FLAGS, "preflight": plan, **event_policy,
            "bundle_sha256": expected_sha256, "stopping_points_per_decade": 100,
            "implementation_and_input_sha256": before,
            "external_source_states": external, "scenarios": scenarios,
            "comparison_metric": "abs(previous-refined)/refined; both zero unscored, one zero fails",
            "hze_comparison_summary": _summary(all_comparisons),
            "hze_metric_group_summaries": _group_summaries(all_comparisons),
            "let_thresholds_mev_cm2_mg": list(LET_THRESHOLDS),
            "source_measure": "piecewise_linear_point_density_on_declared_finite_interval",
            "refinement_method": ("actual_OST_re_evaluation_at_nested_base_midpoints_and_fixed_GCR_lag_guards"
                                  if gcr_lag_boundary_grid else
                                  "actual_OST_re_evaluation_at_nested_geometric_midpoints"),
            "orbit_policy_held_fixed": True, "time_multiplier": "none",
            "limits": ["No physical-accuracy or stopping-model qualification.",
                       "No proton-shielding/secondary or ERB convergence claim.",
                       "Neither monthly GCR access nor mission-average SEP access gives instantaneous peaks.",
                       "Selected integral checks are not a bound for every narrow LET bin.",
                       "Missing pairs and below-anchor residuals remain INCOMPLETE."]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--scenario", action="append", choices=("LEO", "GEO", "HEO"))
    parser.add_argument("--max-level", type=int, choices=(2, 4), default=2)
    parser.add_argument("--max-transport-cases", type=int, default=10000)
    parser.add_argument("--gcr-lag-boundary-grid", action="store_true",
                        help="Opt in to fixed per-ion annual-lag guards; refine only the base grid.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    names = tuple(args.scenario or ("LEO", "GEO", "HEO"))
    plan = preflight(names, max_level=args.max_level, max_transport_cases=args.max_transport_cases,
                     gcr_lag_boundary_grid=args.gcr_lag_boundary_grid)
    print(json.dumps({"preflight": plan}), flush=True)
    report = run_source_grid_matrix(args.bundle, args.sha256, scenario_names=names,
        max_level=args.max_level, max_transport_cases=args.max_transport_cases,
        gcr_lag_boundary_grid=args.gcr_lag_boundary_grid,
        progress=lambda message: print(message, flush=True))
    write_new_json_report(args.output, report)
    print(json.dumps({"sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "summary": report["hze_comparison_summary"], "normative_export_allowed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
