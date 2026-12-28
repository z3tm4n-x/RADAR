"""Separate bounded CATIMA HZE products; never a continuation of SRIM curves."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping

from radar.core.products import SpectrumProduct
from radar.core.spectra import ShieldingDescriptor, Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import (
    AssessmentMode, Particle, RadiationProductKind, RadiationSource, SpectrumAxisKind,
    SpectrumCompleteness, SpectrumLocation, SpectrumQuantity,
)
from radar.core.units import Unit
from radar.core.source_mass import source_mass
from radar.shielding.catima_hze import (
    CatimaIonStoppingTable, CatimaPrimaryTransport, transport_catima_primary,
)
from radar.shielding.primary_let import (
    ElectronicLetProvenance, ElectronicLetResult, convert_primary_electronic_let,
)

_LET_KINDS = {
    RadiationProductKind.MAXIMUM_FLUX: RadiationProductKind.MAXIMUM_LET_FLUX,
    RadiationProductKind.PEAK_FLUX: RadiationProductKind.PEAK_LET_FLUX,
    RadiationProductKind.MISSION_FLUENCE: RadiationProductKind.MISSION_LET_FLUENCE,
}
CATIMA_ELECTRONIC_LET_PROVENANCE = ElectronicLetProvenance(
    model_suffix="catima_electronic_let",
    transformation_name="catima_electronic_let_pushforward",
    diagnostic_reason="CATIMA electronic LET: bounded model; physical qualification pending",
    outside_domain_reason="Supported primary exits outside CATIMA Si electronic-LET domain",
)


@dataclass(frozen=True)
class CatimaHzeProductCase:
    source_kind: RadiationProductKind
    source: RadiationSource
    z: int
    thickness_g_cm2: float
    energy_product: SpectrumProduct | None
    let_product: SpectrumProduct | None
    transport: CatimaPrimaryTransport | None
    let_result: ElectronicLetResult | None
    incomplete_reasons: tuple[str, ...]
    source_zero_by_model: bool = False
    completeness: SpectrumCompleteness = field(default=SpectrumCompleteness.INCOMPLETE, init=False)
    normative_export_allowed: bool = field(default=False, init=False)


@dataclass(frozen=True)
class CatimaHzePipelineResult:
    assessment_mode: AssessmentMode
    cases: tuple[CatimaHzeProductCase, ...]
    normative_export_allowed: bool = field(default=False, init=False)
    completeness: SpectrumCompleteness = field(default=SpectrumCompleteness.INCOMPLETE, init=False)

    @property
    def products(self) -> tuple[SpectrumProduct, ...]:
        return tuple(product for case in self.cases for product in
                     (case.energy_product, case.let_product) if product is not None)

    @property
    def incomplete_reasons(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(reason for case in self.cases for reason in case.incomplete_reasons))


def _zero_ost_input(source: Spectrum1D, mass: float) -> bool:
    """A sampled zero alone (e.g. geomagnetic exclusion) proves nothing."""
    ion = source.species
    if source.source is not RadiationSource.GCR or ion is None or any(source.y):
        return False
    from radar.gcr.parameters import (
        get_ost_akl_parameters, get_ost_gcr_ion_parameters, get_ost_nek_parameter,
    )
    from radar.gcr.source_spectra import GCR_TOTAL_COMPONENT, OST_GCR_SOURCE_VERSION

    origin = source.transformation_chain[0]
    params = get_ost_gcr_ion_parameters().get(ion.symbol)
    return (
        origin.name == "gcr_source_spectrum" and origin.version == OST_GCR_SOURCE_VERSION
        and dict(origin.parameters).get("component") == GCR_TOTAL_COMPONENT
        and params is not None and params.z == ion.atomic_number and params.mass_number == mass
        and params.c == 0 and get_ost_nek_parameter(params.z) is None
        and ion.symbol not in get_ost_akl_parameters()
    )


def calculate_catima_hze_products(
    *, products: tuple[SpectrumProduct, ...], tables: Mapping[int, CatimaIonStoppingTable],
    thicknesses_g_cm2: tuple[float, ...], assessment_mode: AssessmentMode,
    let_edges: tuple[float, ...], output_energy_edges: tuple[float, ...] | None = None,
) -> CatimaHzePipelineResult:
    """Use CATIMA throughout each supported incident/exit path, including below 5 GeV/A.

    No SRIM table, source renormalization, SAS or solid-angle multiplier is used.
    A missing pair is retained as a case, including zero-shield energy identity.
    """
    if not isinstance(assessment_mode, AssessmentMode):
        raise ValueError("An explicit PEAK/CUMULATIVE mode is required.")
    if not isinstance(thicknesses_g_cm2, tuple) or not thicknesses_g_cm2:
        raise ValueError("A nonempty immutable shield list is required.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v < 0
           for v in thicknesses_g_cm2):
        raise ValueError("Shield thickness must be finite and nonnegative.")
    if len(set(thicknesses_g_cm2)) != len(thicknesses_g_cm2):
        raise ValueError("Duplicate shield thicknesses are not permitted.")
    if any(type(z) is not int or not isinstance(table, CatimaIonStoppingTable) or table.z != z
           for z, table in tables.items()):
        raise ValueError("CATIMA table mapping key must match its ion.")
    for grid, allow_zero in ((let_edges, True), (output_energy_edges, False)):
        if grid is None and not allow_zero:
            continue
        if not isinstance(grid, tuple) or len(grid) < 2:
            raise ValueError("Output grids need at least two immutable edges.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
               or (v < 0 if allow_zero else v <= 0) for v in grid):
            raise ValueError("Invalid output grid edges.")
        if any(a >= b for a, b in zip(grid, grid[1:])):
            raise ValueError("Output grid edges must strictly increase.")
    selected = []
    seen = set()
    for product in products:
        if not isinstance(product, SpectrumProduct):
            raise ValueError("Typed SpectrumProduct inputs are required.")
        source = product.spectrum
        if source.particle is not Particle.HZE or source.assessment_mode is not assessment_mode:
            continue
        if source.quantity not in (SpectrumQuantity.DIFFERENTIAL_FLUENCE,
                                   SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
                                   SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX):
            continue
        if (source.source not in (RadiationSource.GCR, RadiationSource.SEP)
                or source.species is None or source.species.is_aggregate
                or source.species.atomic_number is None or product.kind not in _LET_KINDS
                or source.axis_kind is not SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON
                or source.x_unit is not Unit.MEV_PER_NUCLEON
                or source.location not in (SpectrumLocation.ON_ORBIT,
                                           SpectrumLocation.OUTSIDE_MAGNETOSPHERE)):
            raise ValueError("Individual unshielded GCR/SEP energy products are required.")
        violations = tuple(v for v in source.production_contract_violations()
                           if v != "incomplete spectra cannot be released as production results")
        if violations:
            raise ValueError(f"Invalid CATIMA upstream spectrum: {violations}")
        key = source.source, source.species.atomic_number, product.kind
        if key in seen:
            raise ValueError("Duplicate upstream source/ion/product.")
        seen.add(key)
        selected.append((product, source_mass(source)))
    if not selected:
        raise ValueError("No individual HZE source products match the selected mode.")
    cases = []
    for product, mass in selected:
        source = product.spectrum
        assert source.species is not None and source.species.atomic_number is not None
        z = source.species.atomic_number
        table = tables.get(z)
        zero = table is None and _zero_ost_input(source, mass)
        if table is not None and mass != table.mass_parameter_u:
            raise ValueError("Source/table mass mismatch; isotope rounding is forbidden.")
        for thickness in thicknesses_g_cm2:
            if table is None:
                reason = (f"OST GCR Z={z}: zero source coefficient and no NEK/AKL; no CATIMA pair used."
                          if zero else
                          f"CATIMA HZE table pair is unavailable for Z={z}; no SRIM/legacy fallback or zero fill.")
                energy = None
                if thickness == 0:
                    identity = derive_spectrum(
                        source, location=SpectrumLocation.BEHIND_SHIELD,
                        shielding=ShieldingDescriptor("Al", 0.),
                        transformation=TransformationStep("catima_zero_al_identity_without_table", "1",
                                                         (("thickness_g_cm2", "0"),)),
                    )
                    energy = SpectrumProduct(product.kind, mark_spectrum_incomplete(identity, reason),
                                             f"{source.species.symbol}; Al 0 g/cm2; CATIMA incomplete")
                cases.append(CatimaHzeProductCase(
                    product.kind, source.source, z, thickness, energy, None, None, None,
                    source.incomplete_reasons if zero else tuple(dict.fromkeys((*source.incomplete_reasons, reason))),
                    source_zero_by_model=zero,
                ))
                continue
            transport = transport_catima_primary(
                source, table, thickness, source_mass_parameter_u=mass,
                output_edges=None if thickness == 0 else output_energy_edges,
            )
            let = convert_primary_electronic_let(
                transport, let_edges=let_edges, provenance=CATIMA_ELECTRONIC_LET_PROVENANCE,
            )
            cases.append(CatimaHzeProductCase(
                product.kind, source.source, z, thickness,
                SpectrumProduct(product.kind, transport.spectrum,
                                f"{source.species.symbol}; CATIMA Al {thickness:g} g/cm2"),
                SpectrumProduct(_LET_KINDS[product.kind], let.spectrum,
                                f"{source.species.symbol}; CATIMA electronic LET; Al {thickness:g} g/cm2"),
                transport, let,
                tuple(dict.fromkeys((*transport.spectrum.incomplete_reasons, *let.spectrum.incomplete_reasons))),
            ))
    return CatimaHzePipelineResult(assessment_mode, tuple(cases))
