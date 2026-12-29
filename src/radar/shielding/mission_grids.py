"""Opt-in mission grids for the two engineering belt profiles.

The refinements apply to the source evaluation, not the output histogram.
Annual-lag brackets depend on the GCR ion and the actual mission timeline;
the OST model adds and traces them, not this grid builder.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt
from typing import TYPE_CHECKING

from radar.core.constants import (
    DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as GCR,
    DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as SEP_HZE,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV as SEP,
    LEGACY_SEP_PROTON_GRID_MEV,
    SEP_PROTON_EXIT_CENTERS_MEV,
)
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig
from radar.erb.irene import AP9_MEV, IreneMissionErbModel
from radar.erb.mcilwain import _PROTON_EDGES, McIlwainAe8Ap8ErbModel, engineering_grid
from radar.erb.model import ErbModelProtocol
from radar.gcr.model import OstGcrModel
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.sep.model import OstSepModel
from radar.shielding.proton_al import log_bin_edges_from_centers

if TYPE_CHECKING:
    from radar.erb.irene_replay import IreneBlockReplay

Grid = tuple[float, ...]


@dataclass(frozen=True)
class MissionGrids:
    gcr_base: Grid
    sep_proton: Grid
    sep_hze: Grid


def mission_grids(level: int = 2, *, refine_sep_tail: bool = False) -> MissionGrids:
    """Keep archived 4.5 partitions reproducible; refine local SEP proton tails."""
    if type(level) is not int or level not in (2, 4):
        raise ValueError("Mission source refinement requires level 2 or 4.")

    def refine(nodes: Grid) -> Grid:
        # Repeated geometric bisection, not a new logspace: retain the exact
        # old nodes and the rounding of the first midpoints on both levels.
        for _ in range(1 if level == 2 else 2):
            nodes = tuple(x for a, b in zip(nodes, nodes[1:]) for x in (a, sqrt(a * b))) + (
                nodes[-1],
            )
        return nodes

    protons = refine(SEP if refine_sep_tail else LEGACY_SEP_PROTON_GRID_MEV)
    if refine_sep_tail:
        # Equatorial access can open only in the last few GeV. Bisect the
        # high-energy intervals three more times, retaining all native nodes.
        # Retain this resolution through 100 GeV. See matrix_410.md.
        for _ in range(3):
            protons = tuple(
                x for a, b in zip(protons, protons[1:])
                for x in ((a, sqrt(a * b)) if a >= 1000.0 else (a,))
            ) + (protons[-1],)
    return MissionGrids(refine(GCR), protons, refine(SEP_HZE))


def proton_windows(*, extended_sep: bool = False) -> dict[str, Grid]:
    """Exit edges in MeV. Archived GL4 v1 uses the legacy SEP window."""
    return {
        "gcr": log_bin_edges_from_centers(GCR),
        "sep": log_bin_edges_from_centers(
            SEP_PROTON_EXIT_CENTERS_MEV if extended_sep else LEGACY_SEP_PROTON_GRID_MEV
        ),
        "ap8": _PROTON_EDGES,
        "ap9": log_bin_edges_from_centers(AP9_MEV),
    }


def mission_source_models(
    config: CalculationConfig, *, level: int = 2, replay: IreneBlockReplay | None = None,
    refine_sep_tail: bool | None = None,
) -> tuple[OstSepModel, OstGcrModel, ErbModelProtocol]:
    """Use one fixed belt refinement for both source levels; never use a preview."""
    profile = config.methodology.profile
    if profile not in (
        MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
        MethodologyProfile.OST_WITH_IRENE_ERB,
    ):
        raise ValueError("Mission grids require OST sources with McIlwain or full-mission IRENE.")
    if profile is MethodologyProfile.OST_WITH_IRENE_ERB and not (
        config.irene_full_mission or config.irene_fast
    ):
        raise ValueError("The IRENE mission grid requires --irene-full-mission, not ten orbits.")
    if replay is not None and profile is not MethodologyProfile.OST_WITH_IRENE_ERB:
        raise ValueError("Block replay requires the IRENE profile.")

    grids = mission_grids(level, refine_sep_tail=(
        config.mission_grid_v3 if refine_sep_tail is None else refine_sep_tail
    ))
    sep, gcr, erb = source_model_instances_for_pipeline_config(
        config,
        sep_energy_grid_mev=grids.sep_proton,
        sep_hze_energy_grid_mev_per_nucleon=grids.sep_hze,
        gcr_energy_grid_mev_per_nucleon=grids.gcr_base,
    )
    if type(sep) is not OstSepModel or type(gcr) is not OstGcrModel:
        raise ValueError("The mission grid requires OST SEP and GCR.")

    if profile is MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN:
        if not isinstance(erb, McIlwainAe8Ap8ErbModel):
            raise ValueError("Expected the McIlwain belt model.")
        phases, nodes = engineering_grid(config.orbit)
        erb = replace(
            erb,
            anomaly_samples=2 * phases,
            node_samples=2 * nodes,
            true_anomaly=True,
            peak_rounds=9,
        )
    else:
        if not isinstance(erb, IreneMissionErbModel):
            raise ValueError("Expected the full-mission IRENE model.")
        erb = replace(erb, scale=1 if config.irene_fast else 2, replay=replay)
    return sep, replace(gcr, lag_boundary_grid=True), erb
