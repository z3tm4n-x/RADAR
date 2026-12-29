"""CATIMA heavy-ion transport with a verified offline dataset.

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
from radar.pipelines.catima_hze import CatimaHzePipelineResult, calculate_catima_hze_products
from radar.shielding.catima_dataset import CatimaHzeDataset, load_catima_hze_dataset
from radar.shielding.catima_hze import CatimaIonStoppingTable

# Base partition retained for old projects. The offline provider inserts Si
# turning points from its authenticated dataset and the assessment cuts.
DEFAULT_HZE_LET_EDGES = (0., *(10 ** (-4 + 7 * i / 140) for i in range(141)))
LET_CONTROL_THRESHOLDS = (1., 5., 10., 20., 40., 60., 100.)
DEFAULT_CATIMA_SHA256 = "a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283"


def catima_let_edges(dataset: CatimaHzeDataset) -> tuple[float, ...]:
    """One Si grid for all ions and both sources, independent of orbit or shielding."""
    edges = set(DEFAULT_HZE_LET_EDGES)
    edges.update(LET_CONTROL_THRESHOLDS)
    for table in dataset.tables_by_z.values():
        values = table.si_electronic_let
        edges.update((min(values), max(values)))
        # A local turn can concentrate flux even inside the overall LET range.
        edges.update(b for a, b, c in zip(values, values[1:], values[2:])
                     if a < b > c or a > b < c)
    return tuple(sorted(edges))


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
    if any(not a < a + (b - a) / 2 < b for a, b in zip(let_edges, let_edges[1:])):
        raise ValueError("Границы ЛПЭ слишком близки для представления центра канала.")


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
        dataset = load_catima_hze_dataset(path, expected_sha256=expected_sha256)
        return cls(dataset, let_edges=catima_let_edges(dataset))

    def with_let_thresholds(self, thresholds: tuple[float, ...]) -> CatimaHzeTransportOptions:
        """Insert exact cuts before the energy-to-LET calculation, never into its result."""
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not isfinite(t)
               or not self.let_edges[0] <= t < self.let_edges[-1] for t in thresholds):
            raise ValueError("Порог ЛПЭ должен быть внутри сетки, не включая правую границу.")
        edges = tuple(sorted(set(self.let_edges).union(map(float, thresholds))))
        return self if edges == self.let_edges else replace(self, let_edges=edges)

    def calculate(
        self, *, products: tuple[SpectrumProduct, ...], thicknesses_g_cm2: tuple[float, ...],
        assessment_mode: AssessmentMode,
    ) -> CatimaHzePipelineResult:
        return calculate_catima_hze_products(
            products=products, tables=self.dataset.tables_by_z,
            thicknesses_g_cm2=thicknesses_g_cm2, assessment_mode=assessment_mode,
            let_edges=self.let_edges, output_energy_edges=self.output_energy_edges,
        )


HzeTransportOptions: TypeAlias = CatimaHzeTransportOptions
HzeProductPipelineResult: TypeAlias = CatimaHzePipelineResult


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
    *,
    hze_transport: HzeTransportOptions | None = None,
    profile: MethodologyProfile | None = None,
) -> HzeTransportOptions | None:
    """Pass a profile at a calculation boundary, not when reading historical data."""
    if hze_transport is not None and not isinstance(hze_transport, CatimaHzeTransportOptions):
        raise ValueError("Explicit CATIMA transport options are required.")
    selected = hze_transport
    if profile is not None:
        validate_hze_profile(profile, selected)
        if selected is None and profile in DEFAULT_CATIMA_PROFILES:
            return load_default_catima()
    return selected
