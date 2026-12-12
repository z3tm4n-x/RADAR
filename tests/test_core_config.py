import pytest

from radar.core.constants import DEFAULT_SHIELD_THICKNESSES_G_CM2
from radar.core.profiles import MethodologyProfile, SourceModelFamily
from radar.core.project import (
    CalculationConfig,
    MethodologyConfig,
    MissionConfig,
    OrbitConfig,
    ShieldingConfig,
)
from radar.core.types import (
    AssessmentMode,
    DoseQuantity,
    OrbitType,
    ShieldGeometry,
    SolarActivityLevel,
)
from radar.core.units import Unit


def test_default_calculation_config() -> None:
    mission = MissionConfig(
        launch_year=2027,
        lifetime_years=15,
        solar_activity_level=SolarActivityLevel.MEAN,
    )
    orbit = OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0)

    config = CalculationConfig(mission=mission, orbit=orbit)

    assert config.kp == 3
    assert config.dose_quantity is DoseQuantity.ACCUMULATED_DOSE
    assert config.dose_unit is Unit.RAD
    assert config.shielding.geometry is ShieldGeometry.SPHERE
    assert config.shielding.thicknesses_g_cm2 == DEFAULT_SHIELD_THICKNESSES_G_CM2
    assert config.methodology.calculate_gcr_electrons is False
    assert config.methodology.include_bremsstrahlung is True
    assert config.methodology.include_protons_in_let is True
    assert config.assessment_mode is AssessmentMode.CUMULATIVE
    assert config.methodology.solar_cycle_reference_start_year == 2020
    assert config.methodology.solar_cycle_reference_number == 25


def test_lifetime_must_be_integer() -> None:
    with pytest.raises(ValueError, match="integer"):
        MissionConfig(launch_year=2027, lifetime_years=2.5)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 10**400, True])
def test_real_inputs_must_be_finite_numbers(value: float) -> None:
    with pytest.raises(ValueError, match="finite|number"):
        ShieldingConfig((value,))
    with pytest.raises(ValueError, match="finite|number"):
        MissionConfig(2026, 5, sep_exceedance_probability=value)
    with pytest.raises(ValueError, match="finite|number"):
        OrbitConfig(OrbitType.ELLIPTIC, value, 39700, 63.4)
    with pytest.raises(ValueError, match="finite|number"):
        OrbitConfig(OrbitType.ELLIPTIC, 500, value, 63.4)
    with pytest.raises(ValueError, match="finite|number"):
        OrbitConfig.circular(400, value)
    with pytest.raises(ValueError, match="finite|number"):
        OrbitConfig(OrbitType.ELLIPTIC, 500, 39700, 63.4, value)


def test_booleans_and_integer_inputs_are_not_interchangeable() -> None:
    with pytest.raises(ValueError, match="integer"):
        MissionConfig(True, 5)
    with pytest.raises(ValueError, match="integer"):
        MissionConfig(2026, True)
    with pytest.raises(ValueError, match="integer"):
        CalculationConfig(MissionConfig(2026, 5), OrbitConfig.circular(400, 0), kp=True)
    with pytest.raises(ValueError, match="integer"):
        MethodologyConfig(solar_cycle_reference_start_year=True)
    with pytest.raises(ValueError, match="integer"):
        MethodologyConfig(solar_cycle_reference_number=True)
    with pytest.raises(ValueError):
        MethodologyConfig(calculate_gcr_electrons=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MethodologyConfig(include_bremsstrahlung=1)  # type: ignore[arg-type]


def test_kp_default_and_range() -> None:
    mission = MissionConfig(launch_year=2027, lifetime_years=15)
    orbit = OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0)

    assert CalculationConfig(mission=mission, orbit=orbit, kp=3).kp == 3

    with pytest.raises(ValueError, match="0..9"):
        CalculationConfig(mission=mission, orbit=orbit, kp=10)


def test_calculation_config_accepts_only_explicit_assessment_mode() -> None:
    mission = MissionConfig(launch_year=2027, lifetime_years=15)
    orbit = OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0)

    assert (
        CalculationConfig(
            mission=mission,
            orbit=orbit,
            assessment_mode=AssessmentMode.PEAK,
            dose_quantity=DoseQuantity.DOSE_RATE,
            dose_unit=Unit.RAD_PER_SECOND,
        ).assessment_mode
        is AssessmentMode.PEAK
    )

    with pytest.raises(ValueError, match="Assessment mode"):
        CalculationConfig(
            mission=mission,
            orbit=orbit,
            assessment_mode="peak",  # type: ignore[arg-type]
        )


def test_dose_quantity_and_unit_must_match() -> None:
    mission = MissionConfig(launch_year=2027, lifetime_years=15)
    orbit = OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0)

    accumulated_dose_config = CalculationConfig(
        mission=mission,
        orbit=orbit,
        dose_quantity=DoseQuantity.ACCUMULATED_DOSE,
        dose_unit=Unit.RAD,
    )

    assert accumulated_dose_config.dose_quantity is DoseQuantity.ACCUMULATED_DOSE
    assert accumulated_dose_config.dose_unit is Unit.RAD

    dose_rate_config = CalculationConfig(
        mission=mission,
        orbit=orbit,
        assessment_mode=AssessmentMode.PEAK,
        dose_quantity=DoseQuantity.DOSE_RATE,
        dose_unit=Unit.RAD_PER_SECOND,
    )

    assert dose_rate_config.dose_quantity is DoseQuantity.DOSE_RATE
    assert dose_rate_config.dose_unit is Unit.RAD_PER_SECOND

    with pytest.raises(ValueError, match="Accumulated"):
        CalculationConfig(
            mission=mission,
            orbit=orbit,
            dose_quantity=DoseQuantity.ACCUMULATED_DOSE,
            dose_unit=Unit.RAD_PER_SECOND,
        )

    with pytest.raises(ValueError, match="Dose rate"):
        CalculationConfig(
            mission=mission,
            orbit=orbit,
            assessment_mode=AssessmentMode.PEAK,
            dose_quantity=DoseQuantity.DOSE_RATE,
            dose_unit=Unit.RAD,
        )


def test_assessment_mode_and_dose_contract_must_match() -> None:
    mission = MissionConfig(launch_year=2027, lifetime_years=15)
    orbit = OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0)

    with pytest.raises(ValueError, match="Cumulative assessment mode requires"):
        CalculationConfig(
            mission=mission,
            orbit=orbit,
            assessment_mode=AssessmentMode.CUMULATIVE,
            dose_quantity=DoseQuantity.DOSE_RATE,
            dose_unit=Unit.RAD_PER_SECOND,
        )

    with pytest.raises(ValueError, match="Peak assessment mode requires"):
        CalculationConfig(
            mission=mission,
            orbit=orbit,
            assessment_mode=AssessmentMode.PEAK,
            dose_quantity=DoseQuantity.ACCUMULATED_DOSE,
            dose_unit=Unit.RAD,
        )


def test_shielding_is_spherical_and_positive() -> None:
    shielding = ShieldingConfig(thicknesses_g_cm2=(1.0, 0.1, 10.0))

    assert shielding.thicknesses_g_cm2 == (0.1, 1.0, 10.0)
    assert shielding.geometry is ShieldGeometry.SPHERE

    with pytest.raises(ValueError, match="positive"):
        ShieldingConfig(thicknesses_g_cm2=(0.0, 1.0))

    with pytest.raises(ValueError, match="duplicates"):
        ShieldingConfig(thicknesses_g_cm2=(1.0, 1.0))


def test_first_version_methodology_switches_are_strict() -> None:
    with pytest.raises(ValueError, match="GCR electrons"):
        MethodologyConfig(calculate_gcr_electrons=True)

    with pytest.raises(ValueError, match="Bremsstrahlung"):
        MethodologyConfig(include_bremsstrahlung=False)

    methodology = MethodologyConfig(include_protons_in_let=False)
    assert methodology.include_mixed_let_diagnostic is False


def test_circular_orbit_requires_equal_altitudes() -> None:
    with pytest.raises(ValueError, match="Circular orbit"):
        OrbitConfig(
            orbit_type=OrbitType.CIRCULAR,
            perigee_altitude_km=500.0,
            apogee_altitude_km=600.0,
            inclination_deg=82.0,
        )


def test_methodology_config_accepts_profile() -> None:
    methodology = MethodologyConfig(profile=MethodologyProfile.OST_WITH_GOST_SEP_GCR)

    assert methodology.profile is MethodologyProfile.OST_WITH_GOST_SEP_GCR


def test_methodology_config_exposes_profile_spec_and_source_model_contract() -> None:
    methodology = MethodologyConfig(profile=MethodologyProfile.OST_WITH_GOST_SEP_GCR)

    assert methodology.profile_spec.profile is MethodologyProfile.OST_WITH_GOST_SEP_GCR
    assert methodology.source_model_contract.sep_model_family is SourceModelFamily.GOST_SEP
    assert methodology.source_model_contract.gcr_model_family is SourceModelFamily.GOST_GCR
    assert methodology.source_model_contract.erb_model_family is SourceModelFamily.OST_134_1044_2007
