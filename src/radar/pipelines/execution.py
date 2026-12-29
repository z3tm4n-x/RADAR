"""Helpers for executing configured calculation pipelines."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

from radar.core.constants import (
    DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV,
)
from radar.core.project import CalculationConfig
from radar.erb.model import ErbModelProtocol
from radar.gcr.model import GcrModelInput, GcrModelProtocol, GcrModelResult
from radar.gcr.penetration import gcr_rigidity_grid_for_products
from radar.geomagnetic.ost_penetration import JointPenetration, build_joint_ost_penetration
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.pipelines.erb import ErbPipelineResult, calculate_erb_pipeline
from radar.pipelines.gcr import GcrPipelineResult, calculate_gcr_pipeline
from radar.pipelines.sep import SepPipelineResult, calculate_sep_pipeline
from radar.pipelines.sep_source_products import sep_rigidity_grid_for_products
from radar.sep.model import SepModelInput, SepModelProtocol, SepModelResult
from radar.shielding.hze_policy import (
    CatimaHzeTransportOptions, HzeTransportOptions, resolve_hze_transport,
)
from radar.shielding.mission_gl4 import MissionGL4
from radar.solar_activity.model import build_calculation_solar_activity

if TYPE_CHECKING:
    from radar.erb.irene_replay import IreneBlockReplay


@dataclass(frozen=True)
class PipelineSourceModels:
    """Source model instances configured for calculation pipeline execution."""

    sep_model: SepModelProtocol
    gcr_model: GcrModelProtocol
    erb_model: ErbModelProtocol


@dataclass(frozen=True)
class MissionRun:
    """Engineering calculation using a local recipe or an explicitly pinned bundle."""

    gl4: MissionGL4
    replay: IreneBlockReplay | None = None

    def details(self) -> dict[str, str]:
        pins = {"mission_gl4_sha256": self.gl4.fingerprint, "mission_grid": "v3_level2"}
        if self.replay is not None:
            pins["irene_blocks_sha256"] = self.replay.sha256
        return pins

    def bind(self, config: CalculationConfig, transport: HzeTransportOptions | None) -> MissionPipelines:
        from radar.shielding.mission_grids import mission_grids, mission_source_models

        if not isinstance(transport, CatimaHzeTransportOptions):
            raise ValueError("Mission GL4 requires CATIMA for heavy ions.")
        if any(not self.gl4.has_depth(d) for d in config.shielding.thicknesses_g_cm2):
            raise ValueError("Mission GL4: доступны защиты 0.01, 0.1, 1, 3, 10 г/см².")
        # Explicit historical bundles retain their original SEP discretization.
        dense_tail = self.gl4.inputs.get("sep2") != mission_grids().sep_proton
        sep, gcr, erb = mission_source_models(
            config, replay=self.replay, refine_sep_tail=dense_tail,
        )
        if sep.energy_grid_mev != self.gl4.inputs.get("sep2"):
            raise ValueError("Mission GL4 and SEP grids do not match.")
        models = PipelineSourceModels(sep, gcr, erb)
        return MissionPipelines(config, models, transport, self.gl4)


def resolve_mission(config: CalculationConfig, mission: MissionRun | None) -> MissionRun | None:
    """Older projects do not opt in simply because a runtime is installed."""
    if mission is not None or not config.mission_grid_v3:
        return mission
    from radar.shielding.mission_local import LocalMissionGL4

    return MissionRun(LocalMissionGL4.for_config(config))


@dataclass(frozen=True)
class JointSources:
    """Run-local source results and the two reductions of one trajectory."""

    config: CalculationConfig
    models: PipelineSourceModels

    @cached_property
    def sep(self) -> SepModelResult:
        return self.models.sep_model.calculate(SepModelInput(self.config.mission))

    @cached_property
    def gcr(self) -> GcrModelResult:
        return self.models.gcr_model.calculate(
            GcrModelInput(self.config.mission, build_calculation_solar_activity(self.config))
        )

    @cached_property
    def access(self) -> JointPenetration:
        return build_joint_ost_penetration(
            self.config, sep_rigidity_grid_for_products(self.sep.products),
            gcr_rigidity_grid_for_products(self.gcr.products),
        )


@dataclass(frozen=True)
class MissionPipelines:
    config: CalculationConfig
    models: PipelineSourceModels
    transport: CatimaHzeTransportOptions
    gl4: MissionGL4
    joint: JointSources | None = None

    def with_joint_access(self) -> MissionPipelines:
        return replace(self, joint=JointSources(self.config, self.models))

    def sep(self) -> SepPipelineResult:
        return calculate_sep_pipeline(
            config=self.config, sep_model=self.models.sep_model,
            hze_transport=self.transport, mission_gl4=self.gl4, _joint=self.joint,
        )

    def gcr(self) -> GcrPipelineResult:
        return calculate_gcr_pipeline(
            config=self.config, gcr_model=self.models.gcr_model,
            proton_output_energy_centers_mev=DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
            hze_transport=self.transport, mission_gl4=self.gl4, _joint=self.joint,
        )

    def erb(self) -> ErbPipelineResult:
        return calculate_erb_pipeline(
            config=self.config, erb_model=self.models.erb_model, mission_gl4=self.gl4,
        )


def build_pipeline_source_models(
    config: CalculationConfig,
    *,
    sep_energy_grid_mev: tuple[float, ...] | None = (
        DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV
    ),
    sep_hze_energy_grid_mev_per_nucleon: tuple[float, ...] | None = (
        DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    ),
) -> PipelineSourceModels:
    """Build source model instances for configured pipeline execution."""

    if config.mission_grid_v3:
        from radar.shielding.mission_grids import mission_source_models

        if (sep_energy_grid_mev != DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV
                or sep_hze_energy_grid_mev_per_nucleon
                != DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON):
            raise ValueError("Mission GL4 requires its own source grids.")
        return PipelineSourceModels(*mission_source_models(config))

    sep_model, gcr_model, erb_model = source_model_instances_for_pipeline_config(
        config,
        sep_energy_grid_mev=sep_energy_grid_mev,
        sep_hze_energy_grid_mev_per_nucleon=sep_hze_energy_grid_mev_per_nucleon,
    )

    return PipelineSourceModels(
        sep_model=sep_model,
        gcr_model=gcr_model,
        erb_model=erb_model,
    )


def calculate_sep_pipeline_for_config(
    config: CalculationConfig,
    *,
    sep_energy_grid_mev: tuple[float, ...] | None = (
        DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV
    ),
    sep_hze_energy_grid_mev_per_nucleon: tuple[float, ...] | None = (
        DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    ),
    hze_transport: HzeTransportOptions | None = None,
) -> SepPipelineResult:
    """Calculate the configured SEP pipeline."""

    selected = resolve_hze_transport(
        hze_transport=hze_transport,
        profile=config.methodology.profile if sep_hze_energy_grid_mev_per_nucleon is not None else None,
    )

    models = build_pipeline_source_models(
        config,
        sep_energy_grid_mev=sep_energy_grid_mev,
        sep_hze_energy_grid_mev_per_nucleon=sep_hze_energy_grid_mev_per_nucleon,
    )

    mission = resolve_mission(config, None)
    if mission is not None:
        return mission.bind(config, selected).sep()

    if selected is not None:
        return calculate_sep_pipeline(
            config=config, sep_model=models.sep_model, hze_transport=selected,
        )
    return calculate_sep_pipeline(
        config=config,
        sep_model=models.sep_model,
    )


def calculate_gcr_pipeline_for_config(
    config: CalculationConfig,
    *,
    hze_transport: HzeTransportOptions | None = None,
) -> GcrPipelineResult:
    """Calculate the configured GCR pipeline."""

    selected = resolve_hze_transport(
        hze_transport=hze_transport, profile=config.methodology.profile,
    )

    mission = resolve_mission(config, None)
    if mission is not None:
        return mission.bind(config, selected).gcr()
    models = build_pipeline_source_models(config)
    if selected is not None:
        return calculate_gcr_pipeline(
            config=config, gcr_model=models.gcr_model, hze_transport=selected,
        )
    return calculate_gcr_pipeline(
        config=config,
        gcr_model=models.gcr_model,
    )


def calculate_erb_pipeline_for_config(config: CalculationConfig) -> ErbPipelineResult:
    """Calculate the configured ERB pipeline."""

    models = build_pipeline_source_models(config)
    mission = resolve_mission(config, None)
    if mission is not None:
        return calculate_erb_pipeline(config=config, erb_model=models.erb_model, mission_gl4=mission.gl4)
    return calculate_erb_pipeline(
        config=config,
        erb_model=models.erb_model,
    )


__all__ = [
    "MissionPipelines",
    "MissionRun",
    "resolve_mission",
    "PipelineSourceModels",
    "build_pipeline_source_models",
    "calculate_erb_pipeline_for_config",
    "calculate_gcr_pipeline_for_config",
    "calculate_sep_pipeline_for_config",
]
