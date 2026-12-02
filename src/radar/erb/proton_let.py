"""Diagnostic LET of belt protons using the common support-limited Si mapping."""

from radar.core.spectra import Spectrum1D
from radar.core.types import RadiationSource
from radar.shielding.proton_let_diagnostic import (
    ProtonLetDiagnostic as ErbProtonLetDiagnostic,
    calculate_proton_let_diagnostic,
)
from radar.shielding.proton_si_let import ProtonSiLetTable

__all__ = ["ErbProtonLetDiagnostic", "calculate_erb_proton_let_diagnostic"]


def calculate_erb_proton_let_diagnostic(
    energy: Spectrum1D,
    table: ProtonSiLetTable,
) -> ErbProtonLetDiagnostic:
    if energy.source is not RadiationSource.ERB:
        raise ValueError("ERB proton LET requires an ERB proton input.")
    return calculate_proton_let_diagnostic(energy, table)
