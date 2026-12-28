"""Authenticated saved GEO proton sources for bounded grid diagnostics.

No source formula, orbit operator or temporal multiplier is evaluated here.
Loading an authenticated calculation does not qualify its physics or release it.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from enum import Enum
import gzip
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
from radar.core.products import SpectrumProduct
from radar.core.spectra import (
    ModelReference, ParticleSpecies, ShieldingDescriptor, Spectrum1D, TransformationStep,
)
from radar.core.types import (
    AngularBasis, AssessmentMode, LetSpectrumRole, Particle, RadiationProductKind,
    RadiationSource, SpectrumAxisKind, SpectrumCompleteness, SpectrumLocation,
    SpectrumOrdinateBasis, SpectrumQuantity, TemporalBasis,
)
from radar.core.units import Unit
from radar.gcr.event_grid import (
    EVENT_GRID_POLICY, EVENT_GRID_TRACE_NAME, MAX_EVENT_GRID_CANDIDATES_PER_MASS_TO_CHARGE,
    MAX_EVENT_GRID_NODES_PER_ION, grid_sha256,
)
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.geomagnetic.ost_penetration import OST_GEOMAGNETIC_PENETRATION_MODEL
from radar.solar_activity.model import OST_G1_ANNUAL_STEP_MONTHLY_POLICY
from radar.validation.source_grid_matrix import _expected_orbit_parameters, preflight, refine_grid

SOURCE_REPORT_SCHEMA = "radar.stage4.source-grid-matrix.v1"
MAX_COMPRESSED_BYTES = 64 * 1024 * 1024
MAX_DECODED_BYTES = 512 * 1024 * 1024
LEVELS = (1, 2, 4)
_GEO_DURATION_S = 157788000.0
_FALSE_FLAGS = (
    "normative_export_allowed", "physical_accuracy_verified", "stage4_complete",
    "production_defaults_changed", "proton_transport_convergence_verified",
    "orbit_sampling_convergence_verified",
)


@dataclass(frozen=True)
class ProtonGridSources:
    """Six immutable spectra, keyed by source factor and their actual mode."""

    sources: Mapping[tuple[int, AssessmentMode], Spectrum1D]
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


def _normalized(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _normalized(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalized(item) for item in value]
    return value


def _record(value: Any, cls: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {f.name for f in fields(cls)}:
        raise ValueError(f"Expected every declared {cls.__name__} field, and no unknown fields.")
    return dict(value)


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or any(type(item) is not str for item in value):
        raise ValueError("Expected a JSON array of strings.")
    return tuple(value)


def _numbers(value: Any) -> tuple[float, ...]:
    if not isinstance(value, list) or any(
        type(item) not in (int, float) or not isfinite(item) for item in value
    ):
        raise ValueError("Expected a JSON array of finite non-boolean numbers.")
    return tuple(value)


def spectrum_from_json(raw: Any) -> Spectrum1D:
    """Restore the full typed spectrum; reject lossy or partial constructions."""
    try:
        values = _record(raw, Spectrum1D)
        if type(values["model"]) is not str:
            raise ValueError("Spectrum model must be a string.")
        duration = values["mission_duration_s"]
        if duration is not None and (type(duration) not in (int, float) or not isfinite(duration)):
            raise ValueError("Mission duration must be a finite non-boolean number.")
        for name in ("x", "y", "bin_edges"):
            if values[name] is not None:
                values[name] = _numbers(values[name])
        values["incomplete_reasons"] = _strings(values["incomplete_reasons"])
        enum_types: dict[str, Any] = {
            "x_unit": Unit, "y_unit": Unit, "quantity": SpectrumQuantity,
            "particle": Particle, "source": RadiationSource,
            "axis_kind": SpectrumAxisKind, "angular_basis": AngularBasis,
            "temporal_basis": TemporalBasis, "location": SpectrumLocation,
            "assessment_mode": AssessmentMode, "completeness": SpectrumCompleteness,
            "let_role": LetSpectrumRole, "ordinate_basis": SpectrumOrdinateBasis,
        }
        for name, enum in enum_types.items():
            if values[name] is None and name in ("x_unit", "y_unit", "quantity", "particle", "source", "ordinate_basis"):
                raise ValueError("Required spectrum enum must not be null.")
            if values[name] is not None:
                if type(values[name]) is not str:
                    raise ValueError("Enum values must be JSON strings.")
                values[name] = enum(values[name])
        if values["species"] is not None:
            species = _record(values["species"], ParticleSpecies)
            if type(species["is_aggregate"]) is not bool:
                raise ValueError("Species aggregate marker must be an explicit bool.")
            values["species"] = ParticleSpecies(**species)
        if values["shielding"] is not None:
            shield = _record(values["shielding"], ShieldingDescriptor)
            if type(shield["areal_density_g_cm2"]) not in (int, float):
                raise ValueError("Shield thickness must be a non-boolean number.")
            shield["areal_density_unit"] = Unit(shield["areal_density_unit"])
            values["shielding"] = ShieldingDescriptor(**shield)
        if values["model_reference"] is not None:
            reference = _record(values["model_reference"], ModelReference)
            reference["document_refs"] = _strings(reference["document_refs"])
            reference["dataset_refs"] = _strings(reference["dataset_refs"])
            values["model_reference"] = ModelReference(**reference)
        if not isinstance(values["transformation_chain"], list):
            raise ValueError("Transformation chain must be a JSON array.")
        steps = []
        for raw_step in values["transformation_chain"]:
            step = _record(raw_step, TransformationStep)
            if not isinstance(step["parameters"], list):
                raise ValueError("Transformation parameters must be a JSON array.")
            parameters = tuple(_strings(pair) for pair in step["parameters"])
            if any(len(pair) != 2 for pair in parameters):
                raise ValueError("Transformation parameters must contain key/value pairs.")
            step["parameters"] = parameters
            steps.append(TransformationStep(**step))
        values["transformation_chain"] = tuple(steps)
        result = Spectrum1D(**values)
        if _normalized(asdict(result)) != raw:
            raise ValueError("Spectrum deserialization was not lossless.")
        return result
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed typed spectrum JSON.") from exc


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}.")
        result[key] = value
    return result


def _invalid_constant(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {value}.")


def _read_report(path: Path, expected_sha256: str, compressed: int, decoded: int) -> dict[str, Any]:
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("An explicit lowercase SHA256 pin is required.")
    if any(type(size) is not int or size < 1 for size in (compressed, decoded)):
        raise ValueError("Read budgets must be positive integers.")
    if compressed > MAX_COMPRESSED_BYTES or decoded > MAX_DECODED_BYTES:
        raise ValueError("Read budgets cannot exceed the hard source-report limits.")
    if path.stat().st_size > compressed:
        raise ValueError("Compressed source report exceeds its read budget.")
    with path.open("rb") as stream:
        payload = stream.read(compressed + 1)
    if len(payload) > compressed:
        raise ValueError("Compressed source report exceeds its read budget.")
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Source report SHA256 does not match the required pin.")
    try:
        with gzip.GzipFile(fileobj=BytesIO(payload), mode="rb") as stream:
            raw = stream.read(decoded + 1)
    except (OSError, EOFError) as exc:
        raise ValueError("Invalid gzip source report.") from exc
    if len(raw) > decoded:
        raise ValueError("Decoded source report exceeds its read budget.")
    try:
        report: Any = json.loads(raw, object_pairs_hook=_unique_pairs,
                                 parse_constant=_invalid_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid source report JSON.") from exc
    if not isinstance(report, dict):
        raise ValueError("Source report must be a JSON object.")
    return report


def _geo_levels(report: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if (report.get("schema_version") != SOURCE_REPORT_SCHEMA
            or report.get("gcr_lag_boundary_grid") is not True
            or report.get("gcr_lag_grid_policy") != EVENT_GRID_POLICY
            or report.get("source_measure") != "piecewise_linear_point_density_on_declared_finite_interval"
            or report.get("status") != "INCOMPLETE"
            or any(report.get(flag) is not False for flag in _FALSE_FLAGS)):
        raise ValueError("Unsupported source-report schema, policy or qualification flags.")
    scenarios = report.get("scenarios")
    if not isinstance(scenarios, list) or any(not isinstance(row, dict) for row in scenarios):
        raise ValueError("Source report scenarios must be an array of records.")
    geo = [row for row in scenarios if row.get("scenario") == "GEO"]
    if len(geo) != 1:
        raise ValueError("Exactly one GEO scenario is required.")
    # A pinned file can still be an older experiment. The orbit plan is
    # independent of its other scenarios and of the source-grid refinement.
    expected = preflight(("GEO",))
    plan = report["preflight"]
    if (plan["orbit_policy"] != expected["orbit_policy"]
            or [row for row in plan["orbits"] if row["scenario"] == "GEO"] != expected["orbits"]):
        raise ValueError("Saved GEO orbit preflight differs from the current mission grid.")
    config = geo[0]["config"]
    if (config["methodology"]["profile"] != "ost_134_1044_2007"
            or config["methodology"]["solar_activity_monthly_policy"] != OST_G1_ANNUAL_STEP_MONTHLY_POLICY
            or config["mission"]["launch_year"] != 2026
            or config["mission"]["lifetime_years"] != 5
            or config["mission"]["solar_activity_level"] != "mean"
            or config["kp"] != 3
            or config["orbit"]["apogee_altitude_km"] != 35786.0
            or config["orbit"]["perigee_altitude_km"] != 35786.0
            or config["orbit"]["inclination_deg"] != 0.0
            or config["orbit"]["argument_of_perigee_deg"] != 0.0):
        raise ValueError("Only the fixed OST GEO 2026 five-year reference profile is supported.")
    levels = geo[0]["levels"]
    if (not isinstance(levels, list) or len(levels) != 3
            or any(not isinstance(row, dict) or type(row.get("level")) is not int for row in levels)
            or tuple(row["level"] for row in levels) != LEVELS):
        raise ValueError("Exactly the ordered source levels 1, 2 and 4 are required.")
    return levels, _expected_orbit_parameters(expected["orbits"][0], "gcr")


def _check_source(
    spectrum: Spectrum1D, mode: AssessmentMode, operator: dict[str, Any], expected: dict[str, str],
) -> None:
    peak = mode is AssessmentMode.PEAK
    if (spectrum.source is not RadiationSource.GCR or spectrum.particle is not Particle.PROTON
            or spectrum.species != ParticleSpecies("H", 1, 1)
            or spectrum.location is not SpectrumLocation.ON_ORBIT
            or spectrum.shielding is not None or spectrum.assessment_mode is not mode
            or spectrum.axis_kind is not SpectrumAxisKind.KINETIC_ENERGY
            or spectrum.angular_basis is not AngularBasis.OMNIDIRECTIONAL_4PI
            or spectrum.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE
            or spectrum.bin_edges is not None or spectrum.x_unit is not Unit.MEV
            or spectrum.y_unit is not (Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE)
            or spectrum.quantity is not (SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if peak
                                         else SpectrumQuantity.DIFFERENTIAL_FLUENCE)
            or spectrum.temporal_basis is not (TemporalBasis.SOURCE_MAXIMUM if peak else TemporalBasis.MISSION_TOTAL)
            or spectrum.mission_duration_s != (None if peak else _GEO_DURATION_S)
            or spectrum.completeness is not SpectrumCompleteness.INCOMPLETE
            or not spectrum.incomplete_reasons
            or spectrum.model_reference is None
            or "OST 134-1044-2007" not in spectrum.model_reference.document_refs):
        raise ValueError("Saved proton source has an unsupported physical or mode contract.")
    if spectrum.production_contract_violations() != (
        "incomplete spectra cannot be released as production results",
    ):
        raise ValueError("Saved source has contract errors beyond its retained INCOMPLETE status.")
    if tuple(step.name for step in spectrum.transformation_chain) != (
        "gcr_source_spectrum", EVENT_GRID_TRACE_NAME, "mission_products", "geomagnetic_penetration",
    ):
        raise ValueError("Saved source lacks the declared source/mission/orbit provenance chain.")
    source, _, mission, orbit = spectrum.transformation_chain
    if source.version != spectrum.model_reference.version:
        raise ValueError("Saved GCR source version differs between its source trace and model reference.")
    source_parameters = dict(source.parameters)
    mission_parameters = dict(mission.parameters)
    orbit_parameters = dict(orbit.parameters)
    # Both the level operator and the spectrum trace must describe the same
    # full-mission access, even if a legacy report has a valid file pin.
    parameters = {k.removeprefix("operator_"): v for k, v in orbit.parameters
                  if k.startswith("operator_")}
    if (orbit.version != MISSION_ACCESS_VERSION or operator["model_version"] != orbit.version
            or operator["kp"] != 3 or operator["model"] != OST_GEOMAGNETIC_PENETRATION_MODEL
            or operator["model"] != orbit_parameters["penetration_model"]
            or operator["parameters"] != [[k, v] for k, v in parameters.items()]
            or {"minimum_sampling_days", "minimum_orbits"}.intersection(parameters)
            or any(parameters.get(k) != v for k, v in expected.items())):
        raise ValueError("Saved GEO access does not match the full-mission orbit operator.")
    if (source_parameters.get("source_tabulated_mass_parameter") != "1"
            or source_parameters.get("component") != "total"
            or mission_parameters.get("time_bin_count") != "60"
            or mission_parameters.get("aggregation") != ("maximum_flux" if peak else "mission_fluence")
            or any(orbit_parameters.get(k) != v for k, v in {
                "kp": "3", "particle": "proton", "time_multiplier": "none",
                "source_statistic_application": ("source_maximum_not_instantaneous_orbit_maximum"
                                                 if peak else "mission_fluence_no_time_rescaling"),
            }.items())):
        raise ValueError("Saved source/mission/orbit provenance is unsupported.")


def _guard_info(spectrum: Spectrum1D, level: int) -> dict[str, str]:
    steps = [step for step in spectrum.transformation_chain if step.name == EVENT_GRID_TRACE_NAME]
    if len(steps) != 1 or steps[0].version != "1":
        raise ValueError("Exactly one version-1 source guard trace is required.")
    info = dict(steps[0].parameters)
    raw: Any = json.loads(info["guard_energies_mev_per_nucleon"], parse_constant=_invalid_constant)
    guards = _numbers(raw)
    base = refine_grid(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON, level)
    count = int(info["annual_crossing_event_count"])
    candidates = int(info["annual_crossing_candidate_count"])
    width = float(info["max_bracket_relative_width"])
    if (not guards or any(a >= b for a, b in zip(guards, guards[1:]))
            or any(not base[0] <= x <= base[-1] for x in guards)
            or spectrum.x != tuple(sorted(set(base) | set(guards)))
            or info["policy"] != EVENT_GRID_POLICY
            or info["source_timeline_policy"] != OST_G1_ANNUAL_STEP_MONTHLY_POLICY
            or info["source_month_count"] != "60" or info["literal_source_mass_to_charge"] != "1.0"
            or info["solar_timeline_changed"] != "false"
            or info["source_formula_re_evaluation"] != "every_month_at_every_union_node"
            or info["base_grid_sha256"] != grid_sha256(base)
            or info["guard_grid_sha256"] != grid_sha256(guards)
            or int(info["base_node_count"]) != len(base)
            or int(info["final_node_count"]) != len(spectrum.x)
            or int(info["guard_node_count"]) != len(guards)
            or int(info["inserted_guard_node_count"]) != len(spectrum.x) - len(base)
            or not 0 < count <= candidates <= MAX_EVENT_GRID_CANDIDATES_PER_MASS_TO_CHARGE
            or len(guards) > 2 * count or len(spectrum.x) > MAX_EVENT_GRID_NODES_PER_ION
            or not 0 <= int(info["non_adjacent_bracket_count"]) <= count
            or not isfinite(width) or width < 0.0):
        raise ValueError("Saved guard provenance or base/guard union is inconsistent.")
    return info


def load_proton_grid_sources(
    path: Path, expected_sha256: str, *,
    baseline_sources: Mapping[AssessmentMode, Spectrum1D] | None = None,
    require_current_source_version: bool = False,
    max_compressed_bytes: int = MAX_COMPRESSED_BYTES,
    max_decoded_bytes: int = MAX_DECODED_BYTES,
) -> ProtonGridSources:
    """Load exactly six pinned GEO source spectra, without recalculating them.

    ``baseline_sources`` optionally requires exact full-spectrum matches at
    level 1 in both modes. Report paths are supplied by callers, never inferred.
    Pinned historical GCR source versions can be replayed only with the
    current full-mission access policy, never with a 16-day orbit window. Set
    ``require_current_source_version`` to reject a different source model version;
    a version match alone is not evidence that the whole calculation is current.
    Common source ordinates are required to nest exactly (the checked GEO data
    meet this stronger condition, although generic orbit checks allow roundoff).
    """
    if type(require_current_source_version) is not bool:
        raise ValueError("The source version check must be boolean.")
    report = _read_report(path, expected_sha256, max_compressed_bytes, max_decoded_bytes)
    try:
        levels, expected_access = _geo_levels(report)
        sources: dict[tuple[int, AssessmentMode], Spectrum1D] = {}
        trace: dict[tuple[int, AssessmentMode], dict[str, str]] = {}
        for row in levels:
            source_rows = row["on_orbit_sources"]
            if not isinstance(source_rows, list) or any(not isinstance(item, dict) for item in source_rows):
                raise ValueError("On-orbit sources must be an array of records.")
            selected = [item for item in source_rows
                        if item["product"]["spectrum"]["source"] == "gcr"
                        and item["product"]["spectrum"]["particle"] == "proton"]
            if len(selected) != 2 or {item.get("key") for item in selected} != {
                "gcr:peak:1", "gcr:cumulative:1",
            }:
                raise ValueError("Exactly two correctly keyed GCR proton modes are required per level.")
            for mode in AssessmentMode:
                key = f"gcr:{mode.value}:1"
                matches = [item for item in source_rows if item.get("key") == key]
                if len(matches) != 1:
                    raise ValueError(f"Exactly one source is required at level {row['level']}: {key}.")
                product = _record(matches[0]["product"], SpectrumProduct)
                expected_kind = (RadiationProductKind.MAXIMUM_FLUX if mode is AssessmentMode.PEAK
                                 else RadiationProductKind.MISSION_FLUENCE)
                if product["kind"] != expected_kind.value or type(product["label"]) is not str:
                    raise ValueError("Saved source product kind must match its actual mode.")
                spectrum = spectrum_from_json(product["spectrum"])
                _check_source(spectrum, mode, row["orbit_operators"]["gcr"], expected_access)
                index = (row["level"], mode)
                sources[index] = spectrum
                trace[index] = _guard_info(spectrum, row["level"])
        versions = {s.transformation_chain[0].version for s in sources.values()}
        if len(versions) != 1:
            raise ValueError("Cannot combine different GCR source versions across levels or modes.")
        saved_version, = versions
        if require_current_source_version and saved_version != OST_GCR_SOURCE_VERSION:
            raise ValueError(
                f"Saved GCR source version {saved_version} differs from installed {OST_GCR_SOURCE_VERSION}."
            )
        varying = {"base_grid_sha256", "base_node_count", "final_node_count", "inserted_guard_node_count"}
        first = trace[(1, AssessmentMode.PEAK)]
        invariant_trace = {k: v for k, v in first.items() if k not in varying}
        for index, info in trace.items():
            if {k: v for k, v in info.items() if k not in varying} != invariant_trace:
                raise ValueError("Source guard policy changed between modes or refinement levels.")
            spectrum = sources[index]
            if (spectrum.x[0], spectrum.x[-1]) != (
                DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON[0],
                DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON[-1],
            ):
                raise ValueError("Source endpoints changed.")
        for mode in AssessmentMode:
            for low, high in zip(LEVELS, LEVELS[1:]):
                old, new = sources[(low, mode)], sources[(high, mode)]
                lookup = dict(zip(new.x, new.y, strict=True))
                if any(x not in lookup or lookup[x] != y for x, y in zip(old.x, old.y, strict=True)):
                    raise ValueError("Saved source nodes/ordinates do not nest exactly.")
                a, b = asdict(old), asdict(new)
                for field in ("x", "y", "transformation_chain"):
                    a.pop(field)
                    b.pop(field)
                if a != b:
                    raise ValueError("Physical source metadata changed during refinement.")
                if tuple(step for step in old.transformation_chain if step.name != EVENT_GRID_TRACE_NAME) != tuple(
                    step for step in new.transformation_chain if step.name != EVENT_GRID_TRACE_NAME
                ):
                    raise ValueError("Non-grid source/orbit provenance changed during refinement.")
        if baseline_sources is not None:
            if set(baseline_sources) != set(AssessmentMode):
                raise ValueError("Optional baseline must include both actual assessment modes.")
            if any(sources[(1, mode)] != baseline_sources[mode] for mode in AssessmentMode):
                raise ValueError("Level-1 source differs from its required baseline.")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed saved proton source report.") from exc
    metadata: dict[str, object] = {
        "report_sha256": expected_sha256, "schema_version": SOURCE_REPORT_SCHEMA,
        "saved_gcr_source_version": saved_version, "installed_gcr_source_version": OST_GCR_SOURCE_VERSION,
        "gcr_source_version_matches_installed": saved_version == OST_GCR_SOURCE_VERSION,
        "orbit_operator_version": MISSION_ACCESS_VERSION, "orbit_window_s": _GEO_DURATION_S,
        "scenario": "GEO", "levels": LEVELS,
        "source_node_counts": tuple((level, mode.value, len(sources[(level, mode)].x))
                                    for level in LEVELS for mode in AssessmentMode),
        "guard_sha256": first["guard_grid_sha256"],
        "guard_node_count": int(first["guard_node_count"]),
        "endpoints": (sources[(1, AssessmentMode.PEAK)].x[0], sources[(1, AssessmentMode.PEAK)].x[-1]),
        "source_roundtrip_exact": True, "nesting_exact": True,
        "baseline_exact": baseline_sources is not None,
        "source_measure": report["source_measure"], "status": "INCOMPLETE",
        **{flag: False for flag in _FALSE_FLAGS},
    }
    return ProtonGridSources(sources, metadata)


