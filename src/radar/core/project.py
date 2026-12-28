"""Typed project configuration objects."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from radar.core.constants import (
    DEFAULT_DOSE_QUANTITY,
    DEFAULT_DOSE_UNIT,
    DEFAULT_KP,
    DEFAULT_SEP_EXCEEDANCE_PROBABILITY,
    DEFAULT_SHIELD_GEOMETRY,
    DEFAULT_SHIELD_THICKNESSES_G_CM2,
    MAX_KP,
    MIN_KP,
    MIN_LIFETIME_YEARS,
)
from radar.core.dose_units import validate_dose_unit_for_quantity
from radar.core.profiles import (
    DEFAULT_METHODOLOGY_PROFILE,
    MethodologyProfile,
    MethodologyProfileSpec,
    MethodologySourceModelContract,
    SourceModelFamily,
    methodology_profile_spec,
    source_model_contract_for_profile,
    validate_source_model_family_for_profile,
)
from radar.core.types import (
    AssessmentMode,
    DoseQuantity,
    OrbitType,
    RadiationSource,
    ShieldGeometry,
    SolarActivityLevel,
)
from radar.core.units import Unit


# The standards provide a synthetic 11-year activity-cycle table, but they do
# not attach that table to a particular civil year or numbered solar cycle.
# These values are therefore an explicit, user-overridable RADAR scenario
# anchor rather than normative constants from OST 134-1044-2007.
DEFAULT_SOLAR_CYCLE_REFERENCE_START_YEAR = 2020
DEFAULT_SOLAR_CYCLE_REFERENCE_NUMBER = 25
DEFAULT_SOLAR_ACTIVITY_WOLF_VERSION = "1.0"
DEFAULT_SOLAR_ACTIVITY_MONTHLY_POLICY = "ost_g1_annual_step_12_months"


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def finite_project_number(value: object, name: str) -> float:
    """Check a real-valued project input before comparisons or conversion."""

    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


@dataclass(frozen=True)
class MissionConfig:
    """Mission input parameters."""

    launch_year: int
    lifetime_years: int
    solar_activity_level: SolarActivityLevel = SolarActivityLevel.MEAN
    sep_exceedance_probability: float = DEFAULT_SEP_EXCEEDANCE_PROBABILITY

    def __post_init__(self) -> None:
        if not _is_integer(self.launch_year):
            msg = "Launch year must be an integer."
            raise ValueError(msg)

        if not _is_integer(self.lifetime_years):
            msg = "Lifetime must be an integer number of years."
            raise ValueError(msg)

        if self.lifetime_years < MIN_LIFETIME_YEARS:
            msg = "Lifetime must be at least one year."
            raise ValueError(msg)

        if not isinstance(self.solar_activity_level, SolarActivityLevel):
            raise ValueError("Invalid solar activity level.")

        finite_project_number(self.sep_exceedance_probability, "SEP exceedance probability")
        if not 0.0 < self.sep_exceedance_probability < 1.0:
            msg = "SEP exceedance probability must be between 0 and 1."
            raise ValueError(msg)


@dataclass(frozen=True)
class OrbitConfig:
    """Orbit input parameters."""

    orbit_type: OrbitType
    perigee_altitude_km: float
    apogee_altitude_km: float
    inclination_deg: float
    argument_of_perigee_deg: float = 0.0

    @classmethod
    def circular(cls, altitude_km: float, inclination_deg: float) -> OrbitConfig:
        """Create circular orbit configuration."""

        return cls(
            orbit_type=OrbitType.CIRCULAR,
            perigee_altitude_km=altitude_km,
            apogee_altitude_km=altitude_km,
            inclination_deg=inclination_deg,
            argument_of_perigee_deg=0.0,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.orbit_type, OrbitType):
            raise ValueError("Invalid orbit type.")

        finite_project_number(self.perigee_altitude_km, "Perigee altitude")
        finite_project_number(self.apogee_altitude_km, "Apogee altitude")
        finite_project_number(self.inclination_deg, "Inclination")
        finite_project_number(self.argument_of_perigee_deg, "Argument of perigee")

        if self.perigee_altitude_km < 0.0:
            msg = "Perigee altitude must be non-negative."
            raise ValueError(msg)

        if self.apogee_altitude_km < self.perigee_altitude_km:
            msg = "Apogee altitude must be greater than or equal to perigee altitude."
            raise ValueError(msg)

        if not 0.0 <= self.inclination_deg <= 180.0:
            msg = "Inclination must be in the range 0..180 degrees."
            raise ValueError(msg)

        if not 0.0 <= self.argument_of_perigee_deg < 360.0:
            msg = "Argument of perigee must be in the range 0..360 degrees."
            raise ValueError(msg)

        if self.orbit_type is OrbitType.CIRCULAR:
            if self.perigee_altitude_km != self.apogee_altitude_km:
                msg = "Circular orbit must have equal perigee and apogee altitudes."
                raise ValueError(msg)


@dataclass(frozen=True)
class ShieldingConfig:
    """Shielding input parameters."""

    thicknesses_g_cm2: tuple[float, ...] = DEFAULT_SHIELD_THICKNESSES_G_CM2
    geometry: ShieldGeometry = DEFAULT_SHIELD_GEOMETRY

    def __post_init__(self) -> None:
        if not self.thicknesses_g_cm2:
            msg = "Shield thickness list must not be empty."
            raise ValueError(msg)

        if any(
            finite_project_number(value, "Shield thickness") <= 0.0
            for value in self.thicknesses_g_cm2
        ):
            msg = "Shield thicknesses must be positive."
            raise ValueError(msg)

        if len(set(self.thicknesses_g_cm2)) != len(self.thicknesses_g_cm2):
            msg = "Shield thicknesses must not contain duplicates."
            raise ValueError(msg)

        object.__setattr__(self, "thicknesses_g_cm2", tuple(sorted(self.thicknesses_g_cm2)))

        if self.geometry is not ShieldGeometry.SPHERE:
            msg = "Only spherical aluminum shielding is supported in the first version."
            raise ValueError(msg)


@dataclass(frozen=True)
class SourceModelSelectionConfig:
    """Selected source model families for a calculation."""

    profile: MethodologyProfile = DEFAULT_METHODOLOGY_PROFILE
    sep_model_family: SourceModelFamily = SourceModelFamily.OST_134_1044_2007
    gcr_model_family: SourceModelFamily = SourceModelFamily.OST_134_1044_2007
    erb_model_family: SourceModelFamily = SourceModelFamily.OST_134_1044_2007

    @classmethod
    def from_profile(cls, profile: MethodologyProfile) -> SourceModelSelectionConfig:
        """Create model family selection from a methodology profile."""

        contract = source_model_contract_for_profile(profile)
        return cls(
            profile=profile,
            sep_model_family=contract.sep_model_family,
            gcr_model_family=contract.gcr_model_family,
            erb_model_family=contract.erb_model_family,
        )

    @classmethod
    def from_methodology(
        cls,
        methodology: MethodologyConfig,
    ) -> SourceModelSelectionConfig:
        """Create model family selection from methodology settings."""

        return cls.from_profile(methodology.profile)

    @property
    def families_by_source(self) -> dict[RadiationSource, SourceModelFamily]:
        """Return selected model families keyed by radiation source."""

        return {
            RadiationSource.SEP: self.sep_model_family,
            RadiationSource.GCR: self.gcr_model_family,
            RadiationSource.ERB: self.erb_model_family,
        }

    def model_family_for_source(
        self,
        source: RadiationSource,
    ) -> SourceModelFamily:
        """Return selected model family for a radiation source."""

        try:
            return self.families_by_source[source]
        except KeyError as exc:
            msg = f"Unsupported radiation source: {source}"
            raise ValueError(msg) from exc

    def __post_init__(self) -> None:
        validate_source_model_family_for_profile(
            profile=self.profile,
            source=RadiationSource.SEP,
            model_family=self.sep_model_family,
        )
        validate_source_model_family_for_profile(
            profile=self.profile,
            source=RadiationSource.GCR,
            model_family=self.gcr_model_family,
        )
        validate_source_model_family_for_profile(
            profile=self.profile,
            source=RadiationSource.ERB,
            model_family=self.erb_model_family,
        )


@dataclass(frozen=True)
class MethodologyConfig:
    """Methodology switches fixed for the first RADAR version."""

    profile: MethodologyProfile = DEFAULT_METHODOLOGY_PROFILE
    calculate_gcr_electrons: bool = False
    include_bremsstrahlung: bool = True
    include_protons_in_let: bool = True
    solar_cycle_reference_start_year: int = DEFAULT_SOLAR_CYCLE_REFERENCE_START_YEAR
    solar_cycle_reference_number: int = DEFAULT_SOLAR_CYCLE_REFERENCE_NUMBER
    solar_activity_wolf_version: str = DEFAULT_SOLAR_ACTIVITY_WOLF_VERSION
    solar_activity_monthly_policy: str = DEFAULT_SOLAR_ACTIVITY_MONTHLY_POLICY

    @property
    def profile_spec(self) -> MethodologyProfileSpec:
        """Return explicit methodology profile specification."""

        return methodology_profile_spec(self.profile)

    @property
    def source_model_contract(self) -> MethodologySourceModelContract:
        """Return source model family contract for this methodology."""

        return source_model_contract_for_profile(self.profile)

    @property
    def source_model_selection(self) -> SourceModelSelectionConfig:
        """Return source model family selection for this methodology."""

        return SourceModelSelectionConfig.from_methodology(self)

    @property
    def include_mixed_let_diagnostic(self) -> bool:
        """Return whether the legacy proton+HZE LET control is requested.

        ``include_protons_in_let`` is retained in project snapshots for
        compatibility.  It does not alter the canonical HZE-only direct-ion
        assessment spectrum or the separate proton Bendel input path.
        """

        return self.include_protons_in_let

    def __post_init__(self) -> None:
        if not isinstance(self.profile, MethodologyProfile):
            raise ValueError("Invalid methodology profile.")

        if self.calculate_gcr_electrons is not False:
            msg = "GCR electrons are not calculated in the first version."
            raise ValueError(msg)

        if self.include_bremsstrahlung is not True:
            msg = "Bremsstrahlung accounting is required."
            raise ValueError(msg)

        if not isinstance(self.include_protons_in_let, bool):
            msg = "Mixed proton+HZE diagnostic LET switch must be boolean."
            raise ValueError(msg)

        if not _is_integer(self.solar_cycle_reference_start_year):
            msg = "Solar-cycle reference start year must be an integer."
            raise ValueError(msg)

        if not _is_integer(self.solar_cycle_reference_number):
            msg = "Solar-cycle reference number must be an integer."
            raise ValueError(msg)

        if self.solar_cycle_reference_number < 1:
            msg = "Solar-cycle reference number must be positive."
            raise ValueError(msg)

        if self.solar_activity_wolf_version != DEFAULT_SOLAR_ACTIVITY_WOLF_VERSION:
            msg = "The current OST table G.1 timeline supports only Wolf-number version 1.0."
            raise ValueError(msg)

        if self.solar_activity_monthly_policy != DEFAULT_SOLAR_ACTIVITY_MONTHLY_POLICY:
            msg = (
                "The current OST table G.1 timeline supports only the annual-step 12-month policy."
            )
            raise ValueError(msg)


def fast_irene_group(orbit: OrbitConfig) -> int:
    """Parent time cells per estimate in newly created fast projects."""
    return 2 if orbit.apogee_altitude_km < 2000 else 4


@dataclass(frozen=True)
class CalculationConfig:
    """Complete calculation configuration."""

    mission: MissionConfig
    orbit: OrbitConfig
    shielding: ShieldingConfig = ShieldingConfig()
    methodology: MethodologyConfig = MethodologyConfig()
    kp: int = DEFAULT_KP
    dose_quantity: DoseQuantity = DEFAULT_DOSE_QUANTITY
    dose_unit: Unit = DEFAULT_DOSE_UNIT
    assessment_mode: AssessmentMode = AssessmentMode.CUMULATIVE
    ost_erb_longitude_deg: float | None = None
    ost_erb_steps_per_orbit: int | None = None
    irene_full_mission: bool = False
    # Older projects did not opt into the refined source grids and GL4 transport.
    mission_grid_v3: bool = False
    irene_fast: bool = False
    irene_fast_group: int = 1  # Previous projects used individual parent cells.

    @property
    def source_model_selection(self) -> SourceModelSelectionConfig:
        """Return source model family selection for this calculation."""

        return self.methodology.source_model_selection

    def __post_init__(self) -> None:
        if not isinstance(self.assessment_mode, AssessmentMode):
            msg = "Assessment mode must be peak or cumulative."
            raise ValueError(msg)

        if type(self.irene_full_mission) is not bool:
            raise ValueError("irene_full_mission must be a boolean.")
        if type(self.irene_fast) is not bool:
            raise ValueError("irene_fast must be a boolean.")
        if type(self.irene_fast_group) is not int or (
            self.irene_fast_group != 1
            and (not self.irene_fast or self.irene_fast_group != fast_irene_group(self.orbit))
        ):
            raise ValueError("Invalid irene_fast_group for the selected orbit or mode.")
        if self.irene_fast and (
            self.irene_full_mission or not self.mission_grid_v3
            or self.methodology.profile is not MethodologyProfile.OST_WITH_IRENE_ERB
        ):
            raise ValueError("--irene-fast требует отдельный проект AE9/AP9 с сеткой миссии.")
        if (self.irene_full_mission
                and self.source_model_selection.erb_model_family is not SourceModelFamily.IRENE_AE9_AP9):
            raise ValueError("--irene-full-mission требует модель ЕРПЗ AE9/AP9.")
        if type(self.mission_grid_v3) is not bool:
            raise ValueError("mission_grid_v3 must be a boolean.")
        if self.mission_grid_v3:
            if self.methodology.profile not in (
                MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
                MethodologyProfile.OST_WITH_IRENE_ERB,
            ):
                raise ValueError("mission_grid_v3 требует AE8/AP8 Мак-Илвейна или AE9/AP9.")
            if (self.methodology.profile is MethodologyProfile.OST_WITH_IRENE_ERB
                    and not (self.irene_full_mission or self.irene_fast)):
                raise ValueError("mission_grid_v3 для AE9/AP9 требует --irene-full-mission.")
        if self.ost_erb_longitude_deg is not None:
            if self.source_model_selection.erb_model_family is not SourceModelFamily.OST_134_1044_2007:
                raise ValueError("The E.1 track requires the OST ERB model.")
            longitude = finite_project_number(self.ost_erb_longitude_deg, "ERB initial longitude")
            object.__setattr__(self, "ost_erb_longitude_deg", longitude % 360.0)
        if self.ost_erb_steps_per_orbit is not None:
            if self.ost_erb_longitude_deg is None:
                raise ValueError("ERB steps require an explicit initial longitude.")
            # Ten revolutions, two samples per midpoint, 400000-sample orbit budget.
            steps = self.ost_erb_steps_per_orbit
            if not _is_integer(steps) or not 2 <= steps <= 20_000:
                raise ValueError("OST ERB steps per orbit must be an integer in 2..20000.")

        if not _is_integer(self.kp):
            msg = "Kp must be an integer."
            raise ValueError(msg)

        if not MIN_KP <= self.kp <= MAX_KP:
            msg = "Kp must be in the range 0..9."
            raise ValueError(msg)

        validate_dose_unit_for_quantity(
            dose_quantity=self.dose_quantity,
            dose_unit=self.dose_unit,
        )

        if self.assessment_mode is AssessmentMode.CUMULATIVE:
            if self.dose_quantity is not DoseQuantity.ACCUMULATED_DOSE:
                msg = "Cumulative assessment mode requires accumulated dose."
                raise ValueError(msg)
            if self.dose_unit is not Unit.RAD:
                msg = "Cumulative assessment mode requires dose unit rad."
                raise ValueError(msg)
        elif self.assessment_mode is AssessmentMode.PEAK:
            if self.dose_quantity is not DoseQuantity.DOSE_RATE:
                msg = "Peak assessment mode requires dose rate."
                raise ValueError(msg)
            if self.dose_unit is not Unit.RAD_PER_SECOND:
                msg = "Peak assessment mode requires dose unit rad/s."
                raise ValueError(msg)
