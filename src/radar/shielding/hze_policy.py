"""Explicit runtime selection of bounded, observed SRIM HZE stopping data.

This changes the HZE transport provider, not the OST source models. No native
program is launched and no high-energy continuation is inferred. Machine-local
bundle paths are deliberately not persisted in project configuration.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path
import re
from types import MappingProxyType

from radar.core.products import SpectrumProduct
from radar.core.types import AssessmentMode
from radar.pipelines.srim_hze import SrimHzePipelineResult, calculate_srim_hze_products
from radar.shielding.srim_dataset import SrimHzeDataset, load_srim_hze_dataset
from radar.shielding.srim_hze import SrimIonStoppingTable

# A display grid, not a physical support limit. Contributions beyond it remain
# in the LET ledger. Same grid as the previously exercised SRIM product runner.
DEFAULT_SRIM_LET_EDGES = (0., *(10 ** (-4 + 7 * i / 140) for i in range(141)))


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
        for grid, allow_zero in ((self.let_edges, True), (self.output_energy_edges, False)):
            if grid is None and not allow_zero:
                continue
            if not isinstance(grid, tuple) or len(grid) < 3:
                raise ValueError("Output grids require at least three immutable edges.")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
                   or (v < 0 if allow_zero else v <= 0) for v in grid):
                raise ValueError("Output grid edges must be finite and in their physical domain.")
            if any(a >= b for a, b in zip(grid, grid[1:])):
                raise ValueError("Output grid edges must increase strictly.")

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
