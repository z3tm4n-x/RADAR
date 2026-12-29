"""JSON-compatible snapshots for project configuration objects."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import cast

from radar.core.profiles import MethodologyProfile, SourceModelFamily
from radar.core.project import (
    CalculationConfig,
    DEFAULT_SOLAR_ACTIVITY_MONTHLY_POLICY,
    DEFAULT_SOLAR_ACTIVITY_WOLF_VERSION,
    DEFAULT_SOLAR_CYCLE_REFERENCE_NUMBER,
    DEFAULT_SOLAR_CYCLE_REFERENCE_START_YEAR,
    MethodologyConfig,
    MissionConfig,
    OrbitConfig,
    ShieldingConfig,
    SourceModelSelectionConfig,
    finite_project_number,
)
from radar.core.types import (
    AssessmentMode,
    DoseQuantity,
    OrbitType,
    ShieldGeometry,
    SolarActivityLevel,
)
from radar.core.units import Unit


def mission_config_snapshot(mission: MissionConfig) -> dict[str, object]:
    """Return JSON-compatible mission configuration snapshot."""

    return {
        "launch_year": mission.launch_year,
        "lifetime_years": mission.lifetime_years,
        "solar_activity_level": mission.solar_activity_level.value,
        "sep_exceedance_probability": mission.sep_exceedance_probability,
    }


def orbit_config_snapshot(orbit: OrbitConfig) -> dict[str, object]:
    """Return JSON-compatible orbit configuration snapshot."""

    return {
        "orbit_type": orbit.orbit_type.value,
        # Match the reader's numeric type so canonical result IDs survive an
        # API caller passing e.g. 400 instead of 400.0 to OrbitConfig.circular.
        "perigee_altitude_km": float(orbit.perigee_altitude_km),
        "apogee_altitude_km": float(orbit.apogee_altitude_km),
        "inclination_deg": float(orbit.inclination_deg),
        "argument_of_perigee_deg": float(orbit.argument_of_perigee_deg),
    }


def shielding_config_snapshot(shielding: ShieldingConfig) -> dict[str, object]:
    """Return JSON-compatible shielding configuration snapshot."""

    return {
        "thicknesses_g_cm2": list(map(float, shielding.thicknesses_g_cm2)),
        "geometry": shielding.geometry.value,
    }


def source_model_selection_snapshot(
    selection: SourceModelSelectionConfig,
) -> dict[str, object]:
    """Return JSON-compatible source model selection snapshot."""

    return {
        "profile": selection.profile.value,
        "sep_model_family": selection.sep_model_family.value,
        "gcr_model_family": selection.gcr_model_family.value,
        "erb_model_family": selection.erb_model_family.value,
    }


def methodology_config_snapshot(methodology: MethodologyConfig) -> dict[str, object]:
    """Return JSON-compatible methodology configuration snapshot."""

    profile_spec = methodology.profile_spec

    return {
        "profile": methodology.profile.value,
        "documents": list(profile_spec.documents),
        "uses_ost_134_1044_2007": profile_spec.uses_ost_134_1044_2007,
        "uses_gost_sep": profile_spec.uses_gost_sep,
        "uses_gost_gcr": profile_spec.uses_gost_gcr,
        "is_custom": profile_spec.is_custom,
        "calculate_gcr_electrons": methodology.calculate_gcr_electrons,
        "include_bremsstrahlung": methodology.include_bremsstrahlung,
        "include_protons_in_let": methodology.include_protons_in_let,
        "solar_cycle_reference_start_year": (methodology.solar_cycle_reference_start_year),
        "solar_cycle_reference_number": methodology.solar_cycle_reference_number,
        "solar_activity_wolf_version": methodology.solar_activity_wolf_version,
        "solar_activity_monthly_policy": methodology.solar_activity_monthly_policy,
        "source_model_selection": source_model_selection_snapshot(
            methodology.source_model_selection,
        ),
    }


def calculation_config_snapshot(config: CalculationConfig) -> dict[str, object]:
    """Return JSON-compatible calculation configuration snapshot."""

    return {
        "mission": mission_config_snapshot(config.mission),
        "orbit": orbit_config_snapshot(config.orbit),
        "shielding": shielding_config_snapshot(config.shielding),
        "methodology": methodology_config_snapshot(config.methodology),
        "source_model_selection": source_model_selection_snapshot(
            config.source_model_selection,
        ),
        "kp": config.kp,
        **({"irene_full_mission": True} if config.irene_full_mission else {}),
        **({"irene_fast": True} if config.irene_fast else {}),
        **({"irene_fast_group": config.irene_fast_group} if config.irene_fast_group != 1 else {}),
        **({"mission_grid_v3": True} if config.mission_grid_v3 else {}),
        **({"ost_erb_longitude_deg": float(config.ost_erb_longitude_deg)}
           if config.ost_erb_longitude_deg is not None else {}),
        **({"ost_erb_steps_per_orbit": config.ost_erb_steps_per_orbit}
           if config.ost_erb_steps_per_orbit is not None else {}),
        "assessment_mode": config.assessment_mode.value,
        "dose": {
            "quantity": config.dose_quantity.value,
            "unit": config.dose_unit.value,
        },
    }


def calculation_config_snapshot_json(config: CalculationConfig) -> str:
    """Return stable JSON representation of calculation configuration snapshot."""

    return json.dumps(
        calculation_config_snapshot(config),
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
    )


def _json_number(token: str) -> float:
    return finite_project_number(float(token), "Project JSON number")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate project JSON field.")
    return fields


def load_project_json(data: str) -> object:
    """Reject non-standard constants and overflowing exponents even in extra fields."""

    return json.loads(
        data, parse_constant=_json_number, parse_float=_json_number, object_pairs_hook=_unique_fields,
    )


def _required_value(data: Mapping[str, object], key: str) -> object:
    """Return required value from mapping."""

    try:
        return data[key]
    except KeyError as exc:
        msg = f"Required project field is missing: {key}"
        raise ValueError(msg) from exc


def _required_mapping(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Return required nested mapping."""

    value = _required_value(data, key)
    if not isinstance(value, Mapping):
        msg = f"Project field must be an object: {key}"
        raise ValueError(msg)
    return cast("Mapping[str, object]", value)


def _optional_mapping(
    data: Mapping[str, object],
    key: str,
) -> Mapping[str, object] | None:
    """Return optional nested mapping."""

    if key not in data:
        return None
    return _required_mapping(data, key)


def _required_str(data: Mapping[str, object], key: str) -> str:
    """Return required string value."""

    value = _required_value(data, key)
    if not isinstance(value, str):
        msg = f"Project field must be a string: {key}"
        raise ValueError(msg)
    return value


def _required_bool(data: Mapping[str, object], key: str) -> bool:
    """Return required boolean value."""

    value = _required_value(data, key)
    if not isinstance(value, bool):
        msg = f"Project field must be a boolean: {key}"
        raise ValueError(msg)
    return value


def _required_int(data: Mapping[str, object], key: str) -> int:
    """Return required integer value."""

    value = _required_value(data, key)
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"Project field must be an integer: {key}"
        raise ValueError(msg)
    return value


def _required_float(data: Mapping[str, object], key: str) -> float:
    """Return required floating-point value."""

    return finite_project_number(_required_value(data, key), f"Project field {key}")


def _required_float_tuple(data: Mapping[str, object], key: str) -> tuple[float, ...]:
    """Return required tuple of floating-point values."""

    value = _required_value(data, key)
    if not isinstance(value, list):
        msg = f"Project field must be a list: {key}"
        raise ValueError(msg)

    return tuple(finite_project_number(item, f"Project field {key}") for item in value)


def _optional_int(data: Mapping[str, object], key: str, default: int) -> int:
    """Return optional integer value, preserving compatibility with old files."""

    if key not in data:
        return default
    return _required_int(data, key)


def _optional_str(data: Mapping[str, object], key: str, default: str) -> str:
    """Return optional string value, preserving compatibility with old files."""

    if key not in data:
        return default
    return _required_str(data, key)


def _methodology_profile(value: str) -> MethodologyProfile:
    """Return methodology profile parsed from saved value."""

    try:
        return MethodologyProfile(value)
    except ValueError as exc:
        msg = f"Unknown methodology profile: {value}"
        raise ValueError(msg) from exc


def _source_model_family(value: str) -> SourceModelFamily:
    """Return source model family parsed from saved value."""

    try:
        return SourceModelFamily(value)
    except ValueError as exc:
        msg = f"Unknown source model family: {value}"
        raise ValueError(msg) from exc


def _solar_activity_level(value: str) -> SolarActivityLevel:
    """Return solar activity level parsed from saved value."""

    try:
        return SolarActivityLevel(value)
    except ValueError as exc:
        msg = f"Unknown solar activity level: {value}"
        raise ValueError(msg) from exc


def _orbit_type(value: str) -> OrbitType:
    """Return orbit type parsed from saved value."""

    try:
        return OrbitType(value)
    except ValueError as exc:
        msg = f"Unknown orbit type: {value}"
        raise ValueError(msg) from exc


def _shield_geometry(value: str) -> ShieldGeometry:
    """Return shield geometry parsed from saved value."""

    try:
        return ShieldGeometry(value)
    except ValueError as exc:
        msg = f"Unknown shield geometry: {value}"
        raise ValueError(msg) from exc


def _dose_quantity(value: str) -> DoseQuantity:
    """Return dose quantity parsed from saved value."""

    try:
        return DoseQuantity(value)
    except ValueError as exc:
        msg = f"Unknown dose quantity: {value}"
        raise ValueError(msg) from exc


def _assessment_mode(value: str) -> AssessmentMode:
    """Return assessment mode parsed from saved value."""

    try:
        return AssessmentMode(value)
    except ValueError as exc:
        msg = f"Unknown assessment mode: {value}"
        raise ValueError(msg) from exc


def _unit(value: str) -> Unit:
    """Return unit parsed from saved value."""

    try:
        return Unit(value)
    except ValueError as exc:
        msg = f"Unknown unit: {value}"
        raise ValueError(msg) from exc


def mission_config_from_snapshot(data: Mapping[str, object]) -> MissionConfig:
    """Restore mission configuration from saved representation."""

    return MissionConfig(
        launch_year=_required_int(data, "launch_year"),
        lifetime_years=_required_int(data, "lifetime_years"),
        solar_activity_level=_solar_activity_level(
            _required_str(data, "solar_activity_level"),
        ),
        sep_exceedance_probability=_required_float(
            data,
            "sep_exceedance_probability",
        ),
    )


def orbit_config_from_snapshot(data: Mapping[str, object]) -> OrbitConfig:
    """Restore orbit configuration from saved representation."""

    return OrbitConfig(
        orbit_type=_orbit_type(_required_str(data, "orbit_type")),
        perigee_altitude_km=_required_float(data, "perigee_altitude_km"),
        apogee_altitude_km=_required_float(data, "apogee_altitude_km"),
        inclination_deg=_required_float(data, "inclination_deg"),
        argument_of_perigee_deg=_required_float(data, "argument_of_perigee_deg"),
    )


def shielding_config_from_snapshot(data: Mapping[str, object]) -> ShieldingConfig:
    """Restore shielding configuration from saved representation."""

    return ShieldingConfig(
        thicknesses_g_cm2=_required_float_tuple(data, "thicknesses_g_cm2"),
        geometry=_shield_geometry(_required_str(data, "geometry")),
    )


def source_model_selection_from_snapshot(
    data: Mapping[str, object],
) -> SourceModelSelectionConfig:
    """Restore source model selection from saved representation."""

    return SourceModelSelectionConfig(
        profile=_methodology_profile(_required_str(data, "profile")),
        sep_model_family=_source_model_family(_required_str(data, "sep_model_family")),
        gcr_model_family=_source_model_family(_required_str(data, "gcr_model_family")),
        erb_model_family=_source_model_family(_required_str(data, "erb_model_family")),
    )


def methodology_config_from_snapshot(data: Mapping[str, object]) -> MethodologyConfig:
    """Restore methodology configuration from saved representation."""

    methodology = MethodologyConfig(
        profile=_methodology_profile(_required_str(data, "profile")),
        calculate_gcr_electrons=_required_bool(data, "calculate_gcr_electrons"),
        include_bremsstrahlung=_required_bool(data, "include_bremsstrahlung"),
        include_protons_in_let=_required_bool(data, "include_protons_in_let"),
        solar_cycle_reference_start_year=_optional_int(
            data,
            "solar_cycle_reference_start_year",
            DEFAULT_SOLAR_CYCLE_REFERENCE_START_YEAR,
        ),
        solar_cycle_reference_number=_optional_int(
            data,
            "solar_cycle_reference_number",
            DEFAULT_SOLAR_CYCLE_REFERENCE_NUMBER,
        ),
        solar_activity_wolf_version=_optional_str(
            data,
            "solar_activity_wolf_version",
            DEFAULT_SOLAR_ACTIVITY_WOLF_VERSION,
        ),
        solar_activity_monthly_policy=_optional_str(
            data,
            "solar_activity_monthly_policy",
            DEFAULT_SOLAR_ACTIVITY_MONTHLY_POLICY,
        ),
    )

    saved_selection_data = _optional_mapping(data, "source_model_selection")
    if saved_selection_data is not None:
        saved_selection = source_model_selection_from_snapshot(saved_selection_data)
        if saved_selection != methodology.source_model_selection:
            msg = "Source model selection does not match methodology profile."
            raise ValueError(msg)

    return methodology


def calculation_config_from_snapshot(data: Mapping[str, object]) -> CalculationConfig:
    """Restore calculation configuration from saved representation."""

    config = CalculationConfig(
        mission=mission_config_from_snapshot(_required_mapping(data, "mission")),
        orbit=orbit_config_from_snapshot(_required_mapping(data, "orbit")),
        shielding=shielding_config_from_snapshot(_required_mapping(data, "shielding")),
        methodology=methodology_config_from_snapshot(
            _required_mapping(data, "methodology"),
        ),
        kp=_required_int(data, "kp"),
        irene_full_mission=(_required_bool(data, "irene_full_mission")
                            if "irene_full_mission" in data else False),
        irene_fast=(_required_bool(data, "irene_fast") if "irene_fast" in data else False),
        irene_fast_group=(_required_int(data, "irene_fast_group")
                          if "irene_fast_group" in data else 1),
        mission_grid_v3=(_required_bool(data, "mission_grid_v3")
                         if "mission_grid_v3" in data else False),
        ost_erb_longitude_deg=(_required_float(data, "ost_erb_longitude_deg")
                               if "ost_erb_longitude_deg" in data else None),
        ost_erb_steps_per_orbit=(_required_int(data, "ost_erb_steps_per_orbit")
                                 if "ost_erb_steps_per_orbit" in data else None),
        assessment_mode=(
            _assessment_mode(_required_str(data, "assessment_mode"))
            if "assessment_mode" in data
            else AssessmentMode.CUMULATIVE
        ),
        dose_quantity=_dose_quantity(
            _required_str(_required_mapping(data, "dose"), "quantity"),
        ),
        dose_unit=_unit(_required_str(_required_mapping(data, "dose"), "unit")),
    )

    saved_selection_data = _optional_mapping(data, "source_model_selection")
    if saved_selection_data is not None:
        saved_selection = source_model_selection_from_snapshot(saved_selection_data)
        if saved_selection != config.source_model_selection:
            msg = "Source model selection does not match calculation methodology."
            raise ValueError(msg)

    return config


def calculation_config_from_snapshot_json(data: str) -> CalculationConfig:
    """Restore calculation configuration from saved JSON representation."""

    loaded = load_project_json(data)
    if not isinstance(loaded, Mapping):
        msg = "Project JSON root must be an object."
        raise ValueError(msg)

    return calculation_config_from_snapshot(cast("Mapping[str, object]", loaded))
