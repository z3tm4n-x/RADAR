"""Earth radiation belt models."""

from radar.erb.appendix_e import (
    OstErbApproximationFitQuality,
    OstErbElectronApproximationCoefficients,
    OstErbElectronDifferentialApproximationCoefficients,
    OstErbElectronIntegralApproximation,
    OstErbElectronIntegralApproximationFit,
    OstErbProtonApproximationCoefficients,
    OstErbProtonDifferentialApproximationCoefficients,
    OstErbProtonIntegralApproximation,
    OstErbProtonIntegralApproximationFit,
    fit_ost_erb_electron_integral_approximation,
    fit_ost_erb_proton_integral_approximation,
    integrate_differential_flux_tail_power_law,
)
from radar.erb.field import (
    ErbFieldLineSample,
    MagneticFieldVector,
    magnetic_field_at_orbit_sample,
    magnetic_field_vector_km,
    ost_l_shell_b_over_b0,
    shifted_dipole_l_shell_b_over_b0,
    trace_l_shell_b_over_b0,
)
from radar.erb.igrf import IgrfCoefficients, parse_igrf_coefficients
from radar.erb.model import (
    AE8_AP8_ELECTRON_ENERGIES_MEV,
    AE8_AP8_PROTON_ENERGIES_MEV,
    AE8_AP8_RADBELT_REFERENCE,
    Ae8Ap8ErbModel,
    OstErbModel,
    ErbIntegralSpectrum,
    ErbIntegralSpectrumApproximationFit,
    ErbModelInput,
    ErbModelProtocol,
    ErbModelResult,
    StaticErbModel,
    validate_erb_energy_spectrum,
)
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel
from radar.erb.irene import IreneErbModel
from radar.erb.irene_cli import IreneError
from radar.erb.orbit import ErbOrbitGrid, ErbOrbitSample, sample_erb_orbit_grid, sample_erb_orbit_point
from radar.erb.ost_tables import (
    OST_ERB_ELECTRON_ENERGIES_MEV,
    OST_ERB_PROTON_ENERGIES_MEV,
    OstErbFluxTable,
    OstErbInterpolationMode,
    OstErbShell,
    OstErbTableSet,
    load_ost_erb_appendix_a_tables,
)
from radar.erb.radbelt import RadbeltAscMap, parse_radbelt_asc_text
from radar.erb.refinement import ErbRefinement
from radar.erb.resources import ERB_IGRF14_RESOURCE_NAME, load_igrf14_coefficients
from radar.erb.trajectory import ErbTimeTrack, recommended_erb_steps

__all__ = [
    "AE8_AP8_ELECTRON_ENERGIES_MEV",
    "AE8_AP8_PROTON_ENERGIES_MEV",
    "AE8_AP8_RADBELT_REFERENCE",
    "Ae8Ap8ErbModel",
    "McIlwainAe8Ap8ErbModel",
    "IreneErbModel",
    "IreneError",
    "ERB_IGRF14_RESOURCE_NAME",
    "OstErbApproximationFitQuality",
    "OstErbElectronApproximationCoefficients",
    "OstErbElectronDifferentialApproximationCoefficients",
    "OstErbElectronIntegralApproximation",
    "OstErbElectronIntegralApproximationFit",
    "OstErbProtonApproximationCoefficients",
    "OstErbProtonDifferentialApproximationCoefficients",
    "OstErbProtonIntegralApproximation",
    "OstErbProtonIntegralApproximationFit",
    "fit_ost_erb_electron_integral_approximation",
    "fit_ost_erb_proton_integral_approximation",
    "integrate_differential_flux_tail_power_law",
    "ErbFieldLineSample",
    "ErbOrbitGrid",
    "ErbOrbitSample",
    "ErbIntegralSpectrum",
    "ErbIntegralSpectrumApproximationFit",
    "IgrfCoefficients",
    "MagneticFieldVector",
    "OST_ERB_ELECTRON_ENERGIES_MEV",
    "OST_ERB_PROTON_ENERGIES_MEV",
    "OstErbFluxTable",
    "OstErbInterpolationMode",
    "OstErbModel",
    "ErbRefinement",
    "ErbTimeTrack",
    "recommended_erb_steps",
    "OstErbShell",
    "OstErbTableSet",
    "ErbModelInput",
    "ErbModelProtocol",
    "ErbModelResult",
    "RadbeltAscMap",
    "StaticErbModel",
    "magnetic_field_at_orbit_sample",
    "magnetic_field_vector_km",
    "ost_l_shell_b_over_b0",
    "shifted_dipole_l_shell_b_over_b0",
    "load_igrf14_coefficients",
    "load_ost_erb_appendix_a_tables",
    "parse_igrf_coefficients",
    "parse_radbelt_asc_text",
    "sample_erb_orbit_grid",
    "sample_erb_orbit_point",
    "trace_l_shell_b_over_b0",
    "validate_erb_energy_spectrum",
]
