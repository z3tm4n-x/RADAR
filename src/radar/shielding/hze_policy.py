"""Offline CATIMA defaults and explicit historical HZE stopping providers.

This changes the HZE transport provider, not the OST source models. No native
program is launched and no high-energy continuation is inferred. Machine-local
bundle paths are deliberately not persisted in project configuration.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite
import os
from pathlib import Path
import re
import sys
from types import MappingProxyType
from typing import TypeAlias

from radar.core.products import SpectrumProduct
from radar.core.profiles import DEFAULT_CATIMA_PROFILES, MethodologyProfile
from radar.core.types import AssessmentMode
from radar.pipelines.srim_hze import SrimHzePipelineResult, calculate_srim_hze_products
from radar.pipelines.catima_hze import CatimaHzePipelineResult, calculate_catima_hze_products
from radar.shielding.catima_dataset import CatimaHzeDataset, load_catima_hze_dataset
from radar.shielding.catima_hze import CatimaIonStoppingTable
from radar.shielding.srim_dataset import SrimHzeDataset, load_srim_hze_dataset
from radar.shielding.srim_hze import SrimIonStoppingTable

# A display grid, not a physical support limit. Contributions beyond it remain
# in the LET ledger. Same grid as the previously exercised SRIM product runner.
DEFAULT_HZE_LET_EDGES = (0., *(10 ** (-4 + 7 * i / 140) for i in range(141)))
DEFAULT_SRIM_LET_EDGES = DEFAULT_HZE_LET_EDGES  # historical Python API
DEFAULT_CATIMA_SHA256 = "a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283"


def validate_hze_grids(let_edges: tuple[float, ...], energy_edges: tuple[float, ...] | None) -> None:
    for grid, allow_zero in ((let_edges, True), (energy_edges, False)):
        if grid is None and not allow_zero:
            continue
        if not isinstance(grid, tuple) or len(grid) < 3:
            raise ValueError("Output grids require at least three immutable edges.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
               or (v < 0 if allow_zero else v <= 0) for v in grid):
            raise ValueError("Output grid edges must be finite and in their physical domain.")
        if any(a >= b for a, b in zip(grid, grid[1:])):
            raise ValueError("Output grid edges must increase strictly.")


@dataclass(frozen=True)
class SrimHzeTransportOptions:
    """Use exactly this Al/Si pair inventory, without a legacy-table fallback.

    Al: integral of electronic + elastic nuclear stopping, anchored at the
    first measured positive energy; projected ranges are not path ranges.
    Si: electronic stopping only. Below-anchor residuals and unsupported
    incident energies are unresolved, not automatically stopped or zero.
    """

    dataset: SrimHzeDataset
    let_edges: tuple[float, ...] = DEFAULT_SRIM_LET_EDGES
    output_energy_edges: tuple[float, ...] | None = None
    normative_export_allowed: bool = field(default=False, init=False)

    @property
    def backend_id(self) -> str:
        return "srim_observed_bounded"

    @property
    def display_name(self) -> str:
        return "SRIM"

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, SrimHzeDataset):
            raise ValueError("An explicit SRIM HZE dataset is required.")
        if re.fullmatch(r"[0-9a-f]{64}", self.dataset.sha256) is None:
            raise ValueError("SRIM dataset must carry its lowercase SHA256.")
        tables = dict(self.dataset.tables_by_z)
        if any(type(z) is not int or not isinstance(table, SrimIonStoppingTable) or table.z != z
               for z, table in tables.items()):
            raise ValueError("SRIM table identities must match the declared mapping keys.")
        object.__setattr__(self, "dataset", replace(
            self.dataset, tables_by_z=MappingProxyType(tables),
            manifest=MappingProxyType(dict(self.dataset.manifest)),
        ))
        validate_hze_grids(self.let_edges, self.output_energy_edges)

    @classmethod
    def from_bundle(cls, path: Path, *, expected_sha256: str) -> SrimHzeTransportOptions:
        """Authenticate the archive and every native record before calculation."""
        return cls(load_srim_hze_dataset(path, expected_sha256=expected_sha256))

    def calculate(
        self, *, products: tuple[SpectrumProduct, ...], thicknesses_g_cm2: tuple[float, ...],
        assessment_mode: AssessmentMode,
    ) -> SrimHzePipelineResult:
        return calculate_srim_hze_products(
            products=products, tables=self.dataset.tables_by_z,
            thicknesses_g_cm2=thicknesses_g_cm2, assessment_mode=assessment_mode,
            let_edges=self.let_edges, output_energy_edges=self.output_energy_edges,
        )


@dataclass(frozen=True)
class CatimaHzeTransportOptions:
    """Use CATIMA in both materials over its own complete declared table domain.

    This is not a high-energy patch to SRIM and does not qualify CATIMA's model,
    literal-mass interpretation, low-energy origin or nuclear reactions.
    """

    dataset: CatimaHzeDataset
    let_edges: tuple[float, ...] = DEFAULT_HZE_LET_EDGES
    output_energy_edges: tuple[float, ...] | None = None
    normative_export_allowed: bool = field(default=False, init=False)

    @property
    def backend_id(self) -> str:
        return "catima_bounded"

    @property
    def display_name(self) -> str:
        return "CATIMA"

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, CatimaHzeDataset):
            raise ValueError("An explicit CATIMA HZE dataset is required.")
        if (not isinstance(self.dataset.sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.dataset.sha256) is None):
            raise ValueError("CATIMA dataset must carry its lowercase SHA256.")
        tables = dict(self.dataset.tables_by_z)
        if any(type(z) is not int or not isinstance(table, CatimaIonStoppingTable) or table.z != z
               for z, table in tables.items()):
            raise ValueError("CATIMA table identities must match the declared mapping keys.")
        object.__setattr__(self, "dataset", replace(
            self.dataset, tables_by_z=MappingProxyType(tables),
            manifest=MappingProxyType(dict(self.dataset.manifest)),
        ))
        validate_hze_grids(self.let_edges, self.output_energy_edges)

    @classmethod
    def from_bundle(cls, path: Path, *, expected_sha256: str) -> CatimaHzeTransportOptions:
        return cls(load_catima_hze_dataset(path, expected_sha256=expected_sha256))

    def calculate(
        self, *, products: tuple[SpectrumProduct, ...], thicknesses_g_cm2: tuple[float, ...],
        assessment_mode: AssessmentMode,
    ) -> CatimaHzePipelineResult:
        return calculate_catima_hze_products(
            products=products, tables=self.dataset.tables_by_z,
            thicknesses_g_cm2=thicknesses_g_cm2, assessment_mode=assessment_mode,
            let_edges=self.let_edges, output_energy_edges=self.output_energy_edges,
        )


HzeTransportOptions: TypeAlias = SrimHzeTransportOptions | CatimaHzeTransportOptions
HzeProductPipelineResult: TypeAlias = SrimHzePipelineResult | CatimaHzePipelineResult


def default_catima_path() -> Path:
    """Resolve the offline installation, not a path relative to the project or cwd."""
    override = os.environ.get("RADAR_CATIMA_BUNDLE")
    if override is not None:
        path = Path(override)
        if not path.is_absolute():
            raise ValueError("RADAR_CATIMA_BUNDLE: укажите абсолютный путь к комплекту CATIMA.")
        return path
    src = Path(__file__).resolve().parents[2]
    root = src.parent / "local_data" if src.name == "src" else Path(sys.prefix) / "share" / "radar"
    return root / "catima_hze.json"


def load_default_catima() -> CatimaHzeTransportOptions:
    """Authenticate once per calculation; no fallback to another path or physics."""
    path = default_catima_path()
    try:
        return CatimaHzeTransportOptions.from_bundle(path, expected_sha256=DEFAULT_CATIMA_SHA256)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Не удалось загрузить штатный комплект CATIMA: {path}. "
            f"Проверьте RADAR_CATIMA_BUNDLE и SHA256 {DEFAULT_CATIMA_SHA256}. {exc}"
        ) from exc


def validate_hze_profile(profile: MethodologyProfile, selected: HzeTransportOptions | None) -> None:
    """ERB-only alternatives retain CATIMA for OST SEP and GCR."""
    if selected is None or profile is MethodologyProfile.OST_134_1044_2007:
        return
    if profile in (
        MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN, MethodologyProfile.OST_WITH_IRENE_ERB,
    ) and isinstance(selected, CatimaHzeTransportOptions):
        return
    raise ValueError(
        "Explicit HZE transport is available only in the OST profile "
        "or with CATIMA in the AE8/AP8 McIlwain or IRENE engineering profiles."
    )


def resolve_hze_transport(
    *, srim_hze: SrimHzeTransportOptions | None = None,
    hze_transport: HzeTransportOptions | None = None,
    profile: MethodologyProfile | None = None,
) -> HzeTransportOptions | None:
    """Pass a profile at a calculation boundary, not when reading historical data."""
    if srim_hze is not None and not isinstance(srim_hze, SrimHzeTransportOptions):
        raise ValueError("srim_hze must be SrimHzeTransportOptions or None.")
    if hze_transport is not None and not isinstance(
        hze_transport, (SrimHzeTransportOptions, CatimaHzeTransportOptions)
    ):
        raise ValueError("hze_transport must be explicit SRIM or CATIMA transport options.")
    if srim_hze is not None and hze_transport is not None:
        raise ValueError("Select one HZE provider; srim_hze and hze_transport are mutually exclusive.")
    selected = srim_hze if srim_hze is not None else hze_transport
    if profile is not None:
        validate_hze_profile(profile, selected)
        if selected is None and profile in DEFAULT_CATIMA_PROFILES:
            return load_default_catima()
    return selected
