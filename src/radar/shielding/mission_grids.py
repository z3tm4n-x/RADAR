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
    DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV as GCR_PROTON,
    DEFAULT_SEP_HZE_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as SEP_HZE,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV as SEP,
    LEGACY_SEP_PROTON_GRID_MEV,
)
from radar.core.profiles import MethodologyProfile
from radar.core.project import CalculationConfig
from radar.erb.irene import AP9_MEV, IreneMissionErbModel
from radar.erb.mcilwain import _PROTON_EDGES, McIlwainAe8Ap8ErbModel, engineering_grid
from radar.erb.model import ErbModelProtocol
from radar.gcr.cutoff_grid import CutoffGrid
from radar.gcr.model import OstGcrModel
from radar.model_registry import source_model_instances_for_pipeline_config
from radar.sep.model import OstSepModel
from radar.shielding.output_grid import extend_low_edges
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers
from radar.shielding.proton_windows import GCR_EXIT, SEP_EXIT, split_ap9_edges

if TYPE_CHECKING:
    from radar.erb.irene_replay import IreneBlockReplay

Grid = tuple[float, ...]


@dataclass(frozen=True)
class MissionGrids:
    gcr_base: Grid
    gcr_proton: Grid
    sep_proton: Grid
    sep_hze: Grid


def mission_grids(level: int = 2, *, full_protons: bool = False) -> MissionGrids:
    """Keep archived 4.5 partitions reproducible; use 100 GeV locally."""
    if type(level) is not int or level not in (2, 4):
        raise ValueError("Mission source refinement requires level 2 or 4.")

    def refine(nodes: Grid, *, proton: bool = False) -> Grid:
        # Repeated geometric bisection, not a new logspace: retain the exact
        # old nodes and the rounding of the first midpoints on both levels.
        # Both proton sources cross the same geomagnetic threshold. Retain
        # their native nodes but resolve access above 1 GeV before transport.
        bounds: tuple[float, ...] = (0.,) if level == 2 else (0., 0.)
        if proton:
            bounds += (1000.,) * 3
        for lower in bounds:
            nodes = tuple(
                x for a, b in zip(nodes, nodes[1:])
                for x in ((a, sqrt(a * b)) if a >= lower else (a,))
            ) + (nodes[-1],)
        return nodes

    base = refine(GCR)
    return MissionGrids(
        gcr_base=base,
        gcr_proton=refine(GCR_PROTON, proton=True) if full_protons else base,
        sep_proton=refine(SEP, proton=True) if full_protons else refine(LEGACY_SEP_PROTON_GRID_MEV),
        sep_hze=refine(SEP_HZE),
    )


def proton_windows(*, full_protons: bool = False) -> dict[str, Grid]:
    """Base edges before depth-specific splitting; keep the v1 archive contract."""
    ap9 = log_bin_edges_from_centers(AP9_MEV)
    return {
        "gcr": GCR_EXIT.edges if full_protons else log_bin_edges_from_centers(GCR),
        "sep": SEP_EXIT.edges if full_protons else log_bin_edges_from_centers(LEGACY_SEP_PROTON_GRID_MEV),
        "ap8": extend_low_edges(_PROTON_EDGES) if full_protons else _PROTON_EDGES,
        "ap9": extend_low_edges((*ap9[:-1], AP9_MEV[-1])) if full_protons else ap9,
    }


def depth_windows(
    windows: dict[str, Grid], table: ProtonAlRangeEnergyTable, depth: float,
) -> dict[str, Grid]:
    """GL4 must integrate secondary counts on the same cells as primary CSDA."""
    if "ap9" not in windows or windows["ap9"][-1] != AP9_MEV[-1]:
        return windows
    return {**windows, "ap9": split_ap9_edges(windows["ap9"], table, depth)}


def mission_source_models(
    config: CalculationConfig, *, level: int = 2, replay: IreneBlockReplay | None = None,
    full_protons: bool | None = None,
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

    if full_protons is None:
        full_protons = config.mission_grid_v3
    grids = mission_grids(level, full_protons=full_protons)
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
    return sep, replace(
        gcr, lag_boundary_grid=True,
        proton_energy_grid_mev=grids.gcr_proton if full_protons else None,
        cutoff_grid=CutoffGrid(config.orbit, config.kp) if full_protons and level == 2 else None,
    ), erb
