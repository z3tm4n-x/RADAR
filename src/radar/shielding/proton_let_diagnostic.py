"""Support-bounded Si LET histogram of shielded protons, never a proton SEE or dose input."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum

from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import (
    Particle,
    RadiationSource,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.shielding.proton_si_let import ProtonSiLetTable, proton_energy_spectrum_to_let_spectrum


@dataclass(frozen=True)
class ProtonLetDiagnostic:
    spectrum: Spectrum1D | None
    reasons: tuple[str, ...]
    covered_energy_integral: float | None = None
    omitted_energy_integral: float | None = None


def calculate_proton_let_diagnostic(
    energy: Spectrum1D,
    table: ProtonSiLetTable,
) -> ProtonLetDiagnostic:
    """Histogram counts from covered parts of explicit energy bins only.

    An input bin is piecewise constant (bin-average contract). Preserve its
    original centre when supported; otherwise evaluate the representative LET
    at the midpoint of the supported fragment. This uses the shared discrete
    proton histogram, not a continuous differential Jacobian or an extension
    of the Si stopping table. No fluence/time/solid-angle conversion.
    """
    if energy.particle is not Particle.PROTON:
        raise ValueError("Diagnostic proton LET requires a proton input.")
    if energy.location is not SpectrumLocation.BEHIND_SHIELD:
        raise ValueError("Diagnostic proton LET requires a behind-shield spectrum.")
    peak_quantity = (
        SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX
        if energy.source is RadiationSource.SEP
        else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
    )
    allowed = {
        peak_quantity: Unit.DIFFERENTIAL_FLUX,
        SpectrumQuantity.DIFFERENTIAL_FLUENCE: Unit.DIFFERENTIAL_FLUENCE,
    }
    if energy.x_unit is not Unit.MEV or allowed.get(energy.quantity) is not energy.y_unit:
        raise ValueError(
            "Diagnostic proton LET requires source peak/maximum flux or mission fluence in energy."
        )
    edges = energy.bin_edges
    if energy.ordinate_basis is not SpectrumOrdinateBasis.BIN_AVERAGE or edges is None:
        reason = "Diagnostic proton LET needs explicit energy bins after positive Al shielding"
        return ProtonLetDiagnostic(None, (*energy.incomplete_reasons, reason))

    low, high = table.energy_mev[0], table.energy_mev[-1]
    clipped_edges: list[float] = []
    centers: list[float] = []
    densities: list[float] = []
    omitted_parts: list[float] = []
    for i, (center, density) in enumerate(zip(energy.x, energy.y, strict=True)):
        left, right = edges[i], edges[i + 1]
        a, b = max(low, left), min(high, right)
        if a >= b:
            omitted_parts.append((right - left) * density)
            continue
        omitted_parts.extend(((a - left) * density, (right - b) * density))
        if not clipped_edges:
            clipped_edges.append(a)
        clipped_edges.append(b)
        representative = center if a < center < b else a + 0.5 * (b - a)
        if not a < representative < b:
            reason = "supported energy-bin fragment has no representable interior LET lookup point"
            return ProtonLetDiagnostic(None, (*energy.incomplete_reasons, reason))
        centers.append(representative)
        densities.append(density)
    omitted = fsum(omitted_parts)
    if not centers:
        reason = f"no energy-bin overlap with proton Si LET table {low:g}..{high:g} MeV"
        return ProtonLetDiagnostic(None, (*energy.incomplete_reasons, reason), 0.0, omitted)
    covered = derive_spectrum(
        energy,
        x=tuple(centers),
        y=tuple(densities),
        bin_edges=tuple(clipped_edges),
        transformation=TransformationStep(
            name=f"{energy.source.value}_proton_let_energy_support",
            version="1",
            parameters=(
                ("minimum_energy_mev", format(low, ".17g")),
                ("maximum_energy_mev", format(high, ".17g")),
                ("clipping", "constant_density_overlap_original_center_or_fragment_midpoint"),
            ),
        ),
    )
    if edges[0] < low or edges[-1] > high:
        covered = mark_spectrum_incomplete(
            covered,
            f"{energy.source.value.upper()} proton LET covers only the overlap with Si table {low:g}..{high:g} MeV",
        )
    spectrum = proton_energy_spectrum_to_let_spectrum(spectrum=covered, table=table)
    return ProtonLetDiagnostic(
        spectrum,
        spectrum.incomplete_reasons,
        covered.integral_conserved(),
        omitted,
    )
