"""Registered source model classes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from radar.core.constants import (
    DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV,
    DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV,
)
from radar.core.project import CalculationConfig, SourceModelSelectionConfig
from radar.core.profiles import (
    MethodologyProfile,
    SourceModelFamily,
    expected_source_model_family_for_profile,
)
from radar.core.types import RadiationSource
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel, engineering_grid
from radar.erb.irene import IreneErbModel
from radar.erb.model import Ae8Ap8ErbModel, OstErbModel
from radar.erb.trajectory import ErbTimeTrack
from radar.gcr.model import GostGcrModel, OstGcrModel
from radar.sep.event_count import SepEventCountPolicy
from radar.sep.model import GostSepModel, OstSepModel
from radar.solar_activity.gost import GostWolfSeries
from radar.solar_activity.model import (
    MissionSolarActivity,
    build_calculation_solar_activity,
    mission_solar_activity_monthly_wolf_numbers,
)


def verify_erb_runtime(config: CalculationConfig) -> None:
    """Fail before the expensive SEP/GCR work, never when opening a saved project."""
    family = config.source_model_selection.erb_model_family
    if family is SourceModelFamily.IRENE_AE9_AP9:
        from radar.erb.irene_cli import verify_installation

        verify_installation()
    elif family is SourceModelFamily.AE8_AP8_MCILWAIN:
        from radar.erb.irbem import historical_modules

        historical_modules()


@dataclass(frozen=True)
class SourceModelRegistration:
    """Registered source model class."""

    source: RadiationSource
    model_family: SourceModelFamily
    model_class: type[Any]

    @property
    def key(self) -> tuple[RadiationSource, SourceModelFamily]:
        """Return registry key."""

        return (self.source, self.model_family)


@dataclass(frozen=True)
class SourceModelBundle:
    """Registered source model classes selected for a methodology profile."""

    profile: MethodologyProfile
    sep: SourceModelRegistration
    gcr: SourceModelRegistration
    erb: SourceModelRegistration

    @property
    def registrations(self) -> tuple[SourceModelRegistration, ...]:
        """Return registrations in calculation-source order."""

        return (self.sep, self.gcr, self.erb)

    @property
    def model_classes(self) -> tuple[type[Any], ...]:
        """Return model classes in calculation-source order."""

        return tuple(registration.model_class for registration in self.registrations)


REGISTERED_SOURCE_MODELS: tuple[SourceModelRegistration, ...] = (
    SourceModelRegistration(
        source=RadiationSource.SEP,
        model_family=SourceModelFamily.OST_134_1044_2007,
        model_class=OstSepModel,
    ),
    SourceModelRegistration(
        source=RadiationSource.SEP,
        model_family=SourceModelFamily.GOST_SEP,
        model_class=GostSepModel,
    ),
    SourceModelRegistration(
        source=RadiationSource.GCR,
        model_family=SourceModelFamily.OST_134_1044_2007,
        model_class=OstGcrModel,
    ),
    SourceModelRegistration(
        source=RadiationSource.GCR,
        model_family=SourceModelFamily.GOST_GCR,
        model_class=GostGcrModel,
    ),
    SourceModelRegistration(
        source=RadiationSource.ERB,
        model_family=SourceModelFamily.OST_134_1044_2007,
        model_class=OstErbModel,
    ),
    SourceModelRegistration(
        source=RadiationSource.ERB,
        model_family=SourceModelFamily.AE8_AP8,
        model_class=Ae8Ap8ErbModel,
    ),
    SourceModelRegistration(
        source=RadiationSource.ERB,
        model_family=SourceModelFamily.AE8_AP8_MCILWAIN,
        model_class=McIlwainAe8Ap8ErbModel,
    ),
    SourceModelRegistration(
        source=RadiationSource.ERB,
        model_family=SourceModelFamily.IRENE_AE9_AP9,
        model_class=IreneErbModel,
    ),
)

_SOURCE_MODEL_REGISTRY: dict[
    tuple[RadiationSource, SourceModelFamily],
    SourceModelRegistration,
] = {registration.key: registration for registration in REGISTERED_SOURCE_MODELS}


def registered_source_model_families(
    source: RadiationSource,
) -> tuple[SourceModelFamily, ...]:
    """Return registered model families for a radiation source."""

    return tuple(
        registration.model_family
        for registration in REGISTERED_SOURCE_MODELS
        if registration.source is source
    )


def source_model_registration(
    source: RadiationSource,
    model_family: SourceModelFamily,
) -> SourceModelRegistration:
    """Return registered source model class metadata."""

    try:
        return _SOURCE_MODEL_REGISTRY[(source, model_family)]
    except KeyError as exc:
        msg = (
            f"No registered source model for source {source.value} "
            f"and model family {model_family.value}."
        )
        raise ValueError(msg) from exc


def source_model_class(
    source: RadiationSource,
    model_family: SourceModelFamily,
) -> type[Any]:
    """Return registered source model class."""

    return source_model_registration(
        source=source,
        model_family=model_family,
    ).model_class


def source_model_registration_for_profile(
    profile: MethodologyProfile,
    source: RadiationSource,
) -> SourceModelRegistration:
    """Return registered source model class for a profile and source."""

    model_family = expected_source_model_family_for_profile(
        profile=profile,
        source=source,
    )
    return source_model_registration(
        source=source,
        model_family=model_family,
    )


def source_model_class_for_profile(
    profile: MethodologyProfile,
    source: RadiationSource,
) -> type[Any]:
    """Return registered source model class for a profile and source."""

    return source_model_registration_for_profile(
        profile=profile,
        source=source,
    ).model_class


def source_model_bundle_for_profile(profile: MethodologyProfile) -> SourceModelBundle:
    """Return registered source model bundle for a methodology profile."""

    return SourceModelBundle(
        profile=profile,
        sep=source_model_registration_for_profile(
            profile=profile,
            source=RadiationSource.SEP,
        ),
        gcr=source_model_registration_for_profile(
            profile=profile,
            source=RadiationSource.GCR,
        ),
        erb=source_model_registration_for_profile(
            profile=profile,
            source=RadiationSource.ERB,
        ),
    )


def _model_instance(
    registration: SourceModelRegistration,
    kwargs: dict[str, Any] | None,
) -> Any:
    """Instantiate a registered source model with optional constructor kwargs."""

    return registration.model_class(**(kwargs or {}))


def source_model_instances_for_profile(
    profile: MethodologyProfile,
    *,
    sep_kwargs: dict[str, Any] | None = None,
    gcr_kwargs: dict[str, Any] | None = None,
    erb_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any]:
    """Return SEP, GCR and ERB model instances for a methodology profile."""

    bundle = source_model_bundle_for_profile(profile)
    return (
        _model_instance(bundle.sep, sep_kwargs),
        _model_instance(bundle.gcr, gcr_kwargs),
        _model_instance(bundle.erb, erb_kwargs),
    )


def _normalized_gcr_energy_grid_mev_per_nucleon(
    gcr_energy_grid_mev_per_nucleon: tuple[float, ...],
) -> tuple[float, ...]:
    """Return a validated GCR energy-per-nucleon grid."""

    if not gcr_energy_grid_mev_per_nucleon:
        msg = "GCR energy grid must not be empty."
        raise ValueError(msg)

    return tuple(float(value) for value in gcr_energy_grid_mev_per_nucleon)


def _normalized_sep_energy_grid_mev(
    sep_energy_grid_mev: tuple[float, ...],
) -> tuple[float, ...]:
    """Return a validated SEP proton energy grid."""

    if not sep_energy_grid_mev:
        msg = "SEP energy grid must not be empty."
        raise ValueError(msg)

    return tuple(float(value) for value in sep_energy_grid_mev)


def _normalized_sep_hze_energy_grid_mev_per_nucleon(
    sep_hze_energy_grid_mev_per_nucleon: tuple[float, ...],
) -> tuple[float, ...]:
    """Return a validated SEP HZE energy-per-nucleon grid."""

    if not sep_hze_energy_grid_mev_per_nucleon:
        msg = "SEP HZE energy grid must not be empty."
        raise ValueError(msg)

    return tuple(float(value) for value in sep_hze_energy_grid_mev_per_nucleon)


def _ost_sep_kwargs_from_config(
    config: CalculationConfig,
    *,
    sep_energy_grid_mev: tuple[float, ...],
    sep_hze_energy_grid_mev_per_nucleon: tuple[float, ...] | None = None,
    solar_activity: MissionSolarActivity | None = None,
) -> dict[str, Any]:
    """Return constructor kwargs for configured OST/GOST SEP proton source models."""

    if solar_activity is None:
        solar_activity = build_calculation_solar_activity(config)

    kwargs: dict[str, Any] = {
        "energy_grid_mev": _normalized_sep_energy_grid_mev(sep_energy_grid_mev),
        "monthly_smoothed_wolf_numbers": mission_solar_activity_monthly_wolf_numbers(
            solar_activity,
        ),
    }

    if sep_hze_energy_grid_mev_per_nucleon is not None:
        kwargs["hze_energy_grid_mev_per_nucleon"] = _normalized_sep_hze_energy_grid_mev_per_nucleon(
            sep_hze_energy_grid_mev_per_nucleon,
        )

    return kwargs


def source_model_instances_for_config(
    config: CalculationConfig,
    *,
    gost_wolf_series: GostWolfSeries | None = None,
    sep_energy_grid_mev: tuple[float, ...] | None = None,
    sep_hze_energy_grid_mev_per_nucleon: tuple[float, ...] | None = None,
    gcr_energy_grid_mev_per_nucleon: tuple[float, ...] | None = None,
) -> tuple[Any, Any, Any]:
    """Return SEP, GCR and ERB model instances configured from calculation input.

    Explicit monthly data apply only to GOST sources. Other components
    keep their original OST calendar, including NEK and AKL.
    """

    sep_kwargs: dict[str, Any] | None = None
    gcr_kwargs: dict[str, Any] | None = None
    erb_kwargs: dict[str, Any] | None = None
    solar_activity = build_calculation_solar_activity(config)

    if gcr_energy_grid_mev_per_nucleon is not None:
        gcr_kwargs = {
            "energy_grid_mev_per_nucleon": (
                _normalized_gcr_energy_grid_mev_per_nucleon(
                    gcr_energy_grid_mev_per_nucleon,
                )
            ),
            "solar_activity": solar_activity,
        }
    elif config.source_model_selection.gcr_model_family in (
        SourceModelFamily.OST_134_1044_2007,
        SourceModelFamily.GOST_GCR,
    ):
        gcr_kwargs = {"solar_activity": solar_activity}

    if config.source_model_selection.erb_model_family in (
        SourceModelFamily.OST_134_1044_2007,
        SourceModelFamily.AE8_AP8,
        SourceModelFamily.AE8_AP8_MCILWAIN,
    ):
        erb_kwargs = {"solar_activity": solar_activity}
        if config.source_model_selection.erb_model_family is SourceModelFamily.AE8_AP8_MCILWAIN:
            phases, nodes = engineering_grid(config.orbit)
            erb_kwargs.update(anomaly_samples=phases, node_samples=nodes,
                              true_anomaly=True, peak_rounds=9, adaptive_sampling=True)
        if config.ost_erb_longitude_deg is not None:
            erb_kwargs["trajectory"] = ErbTimeTrack(
                config.ost_erb_longitude_deg, config.ost_erb_steps_per_orbit,
            )
        if config.source_model_selection.erb_model_family is SourceModelFamily.AE8_AP8:
            # Production AE8/AP8 blending follows the same explicit OST G.1
            # calendar as SEP/GCR.  The model's legacy ``cosrad`` default is
            # retained for direct external-regression use.
            erb_kwargs["solar_mode"] = "ost"

    if sep_hze_energy_grid_mev_per_nucleon is not None and sep_energy_grid_mev is None:
        msg = "SEP HZE energy grid requires SEP proton energy grid."
        raise ValueError(msg)

    if sep_energy_grid_mev is not None and config.source_model_selection.sep_model_family in (
        SourceModelFamily.OST_134_1044_2007,
        SourceModelFamily.GOST_SEP,
    ):
        sep_kwargs = _ost_sep_kwargs_from_config(
            config,
            sep_energy_grid_mev=sep_energy_grid_mev,
            sep_hze_energy_grid_mev_per_nucleon=(sep_hze_energy_grid_mev_per_nucleon),
            solar_activity=solar_activity,
        )

    selection = config.source_model_selection
    if selection.sep_model_family is SourceModelFamily.GOST_SEP and sep_kwargs is not None:
        if gost_wolf_series is None:
            sep_kwargs["uses_ost_g1_proxy"] = True
        else:
            sep_kwargs["gost_wolf_series"] = gost_wolf_series
            sep_kwargs["monthly_smoothed_wolf_numbers"] = gost_wolf_series.mission_values(
                config.mission.launch_year, config.mission.lifetime_years,
            )
            sep_kwargs["event_count_policy"] = (
                SepEventCountPolicy.GOST_R_25645_165_2025_W2_0 if gost_wolf_series.version == "2.0"
                else SepEventCountPolicy.GOST_R_25645_165_2025_W1_0
            )
    if gost_wolf_series is not None:
        if selection.gcr_model_family is SourceModelFamily.GOST_GCR and gcr_kwargs is not None:
            gcr_kwargs["gost_wolf_series"] = gost_wolf_series
        elif sep_kwargs is None or selection.sep_model_family is not SourceModelFamily.GOST_SEP:
            raise ValueError("GOST Wolf series supplied without a configured GOST source.")

    sep, gcr, erb = source_model_instances_for_selection(
        config.source_model_selection,
        sep_kwargs=sep_kwargs,
        gcr_kwargs=gcr_kwargs,
        erb_kwargs=erb_kwargs,
    )
    if config.irene_full_mission or config.irene_fast:
        from radar.erb.irene import IreneMissionErbModel

        erb = IreneMissionErbModel()
    return sep, gcr, erb


def source_model_instances_for_pipeline_config(
    config: CalculationConfig,
    *,
    gost_wolf_series: GostWolfSeries | None = None,
    sep_energy_grid_mev: tuple[float, ...] | None = (DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV),
    sep_hze_energy_grid_mev_per_nucleon: tuple[float, ...] | None = (
        DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    ),
    gcr_energy_grid_mev_per_nucleon: tuple[float, ...] | None = (
        DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    ),
) -> tuple[Any, Any, Any]:
    """Return source model instances configured for production pipeline execution."""

    sep, gcr, erb = source_model_instances_for_config(
        config,
        gost_wolf_series=gost_wolf_series,
        sep_energy_grid_mev=sep_energy_grid_mev,
        sep_hze_energy_grid_mev_per_nucleon=sep_hze_energy_grid_mev_per_nucleon,
        gcr_energy_grid_mev_per_nucleon=gcr_energy_grid_mev_per_nucleon,
    )
    if (isinstance(gcr, OstGcrModel)
            and gcr_energy_grid_mev_per_nucleon == DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON):
        gcr = replace(gcr, proton_energy_grid_mev=DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV)
    return sep, gcr, erb


def source_model_classes_for_profile(
    profile: MethodologyProfile,
) -> tuple[type[Any], type[Any], type[Any]]:
    """Return SEP, GCR and ERB model classes for a methodology profile."""

    bundle = source_model_bundle_for_profile(profile)
    return (
        bundle.sep.model_class,
        bundle.gcr.model_class,
        bundle.erb.model_class,
    )


def source_model_bundle_for_selection(
    selection: SourceModelSelectionConfig,
) -> SourceModelBundle:
    """Return registered source model bundle for explicit model family selection."""

    return SourceModelBundle(
        profile=selection.profile,
        sep=source_model_registration(
            source=RadiationSource.SEP,
            model_family=selection.sep_model_family,
        ),
        gcr=source_model_registration(
            source=RadiationSource.GCR,
            model_family=selection.gcr_model_family,
        ),
        erb=source_model_registration(
            source=RadiationSource.ERB,
            model_family=selection.erb_model_family,
        ),
    )


def source_model_instances_for_selection(
    selection: SourceModelSelectionConfig,
    *,
    sep_kwargs: dict[str, Any] | None = None,
    gcr_kwargs: dict[str, Any] | None = None,
    erb_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any]:
    """Return SEP, GCR and ERB model instances for explicit model family selection."""

    bundle = source_model_bundle_for_selection(selection)
    return (
        _model_instance(bundle.sep, sep_kwargs),
        _model_instance(bundle.gcr, gcr_kwargs),
        _model_instance(bundle.erb, erb_kwargs),
    )


def source_model_classes_for_selection(
    selection: SourceModelSelectionConfig,
) -> tuple[type[Any], type[Any], type[Any]]:
    """Return SEP, GCR and ERB model classes for explicit model family selection."""

    bundle = source_model_bundle_for_selection(selection)
    return (
        bundle.sep.model_class,
        bundle.gcr.model_class,
        bundle.erb.model_class,
    )
