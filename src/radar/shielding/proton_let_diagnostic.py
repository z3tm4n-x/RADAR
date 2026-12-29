"""Support-bounded Si LET histogram of shielded protons, never a proton SEE or dose input."""

from __future__ import annotations

from dataclasses import dataclass

from radar.core.spectra import Spectrum1D
from radar.core.types import (
    Particle,
    RadiationSource,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.shielding.proton_si_let import ProtonSiLetTable, map_proton_spectrum_to_let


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
    """Map the shielded total, preserving the original energy representation.

    Positive Al uses explicit bin averages. An identified zero-Al transport
    can instead preserve point samples: integrate between its original nodes
    without extending the first or last sample to an invented half-bin.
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
    if energy.ordinate_basis is SpectrumOrdinateBasis.POINT_SAMPLE:
        shield = energy.shielding
        if (
            shield is None
            or shield.areal_density_g_cm2 != 0.0
            or shield.material.lower() not in ("al", "aluminium", "aluminum")
        ):
            reason = "Diagnostic proton LET needs explicit energy bins or a zero-Al point spectrum"
            return ProtonLetDiagnostic(None, (*energy.incomplete_reasons, reason))

    domain = energy.bin_edges or energy.x
    low, high = table.energy_mev[0], table.energy_mev[-1]
    if max(domain[0], low) >= min(domain[-1], high):
        reason = f"no energy interval overlaps proton Si LET table {low:g}..{high:g} MeV"
        return ProtonLetDiagnostic(
            None, (*energy.incomplete_reasons, reason), 0.0, energy.integral_conserved(),
        )

    spectrum, ledger = map_proton_spectrum_to_let(spectrum=energy, table=table)
    return ProtonLetDiagnostic(
        spectrum, spectrum.incomplete_reasons,
        ledger.supported_integral, ledger.outside_table_integral,
    )
