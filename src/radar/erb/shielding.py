"""ERB shielding product construction.

This module implements proton and primary electron transport through aluminium.
Bremsstrahlung, dose and single-event-effect calculations are deferred until
their physical models are specified.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

from radar.core.products import SpectrumProduct
from radar.core.source_products import validate_product_allowed_for_source
from radar.core.spectra import ShieldingDescriptor, Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import Particle, RadiationSource, SpectrumLocation, SpectrumOrdinateBasis
from radar.erb.model import validate_erb_energy_spectrum
from radar.shielding.electron_al import shield_electron_spectrum_primary_through_al
from radar.shielding.proton_al import shield_proton_spectrum_primary_through_al
from radar.shielding.proton_al_secondary import (
    calculate_secondary_proton_spectrum_through_al,
    combine_primary_and_secondary_proton_spectra,
)
from radar.shielding.proton_al_survival import (
    apply_proton_nonelastic_survival_to_primary_spectrum,
)
from radar.shielding.resources import ShieldingNormativeTables
from radar.shielding.proton_windows import ap9_exit_window

ERB_PROTON_AL_SHIELDING_MODEL = "erb_proton_al_shielding_primary_survival_secondary"
ERB_ELECTRON_AL_SHIELDING_MODEL = "erb_electron_al_shielding_primary_csda"
ERB_ELECTRON_AL_NO_BREMSSTRAHLUNG_TRANSPORT = "electron_bremsstrahlung_transport_not_included"
ERB_ELECTRON_AL_NO_SECONDARY_PARTICLES = "electron_secondary_particles_not_included"
ERB_PROTON_AL_CENTERED_SPHERICAL_SHELL = "centered_spherical_shell"
ERB_PROTON_AL_NO_HIDDEN_4PI = "no_hidden_4pi_factor"
ERB_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON = (
    "proton nonelastic survival was not included"
)
ERB_PROTON_SECONDARY_OMITTED_REASON = "secondary proton production was not included"


@dataclass(frozen=True)
class ErbProtonShieldingResult:
    """Intermediate and total ERB proton spectra behind aluminium shielding."""

    primary: Spectrum1D
    primary_survived: Spectrum1D
    secondary: Spectrum1D
    total: Spectrum1D
    thickness_g_cm2: float
    nonelastic_survival: bool
    secondary_protons: bool

    def __post_init__(self) -> None:
        if not isfinite(self.thickness_g_cm2):
            msg = "ERB proton shielding thickness must be finite."
            raise ValueError(msg)

        if self.thickness_g_cm2 < 0.0:
            msg = "ERB proton shielding thickness must be non-negative."
            raise ValueError(msg)

        for spectrum in (self.primary, self.primary_survived, self.secondary, self.total):
            _validate_erb_proton_spectrum(spectrum)


@dataclass(frozen=True)
class ErbElectronShieldingResult:
    """Primary ERB electron spectrum behind aluminium shielding."""

    primary: Spectrum1D
    thickness_g_cm2: float

    def __post_init__(self) -> None:
        if not isfinite(self.thickness_g_cm2):
            msg = "ERB electron shielding thickness must be finite."
            raise ValueError(msg)

        if self.thickness_g_cm2 < 0.0:
            msg = "ERB electron shielding thickness must be non-negative."
            raise ValueError(msg)

        _validate_erb_electron_spectrum(self.primary)


def _validate_erb_proton_spectrum(spectrum: Spectrum1D) -> None:
    validate_erb_energy_spectrum(spectrum)

    if spectrum.source is not RadiationSource.ERB:
        msg = "ERB proton shielding requires an ERB spectrum."
        raise ValueError(msg)

    if spectrum.particle is not Particle.PROTON:
        msg = "ERB proton shielding requires a proton spectrum."
        raise ValueError(msg)


def _validate_erb_electron_spectrum(spectrum: Spectrum1D) -> None:
    validate_erb_energy_spectrum(spectrum)

    if spectrum.source is not RadiationSource.ERB:
        msg = "ERB electron shielding requires an ERB spectrum."
        raise ValueError(msg)

    if spectrum.particle is not Particle.ELECTRON:
        msg = "ERB electron shielding requires an electron spectrum."
        raise ValueError(msg)


def _zero_spectrum_like(
    spectrum: Spectrum1D,
    *,
    model: str,
    thickness_g_cm2: float,
) -> Spectrum1D:
    return derive_spectrum(
        spectrum,
        y=tuple(0.0 for _ in spectrum.x),
        particle=Particle.PROTON,
        model=model,
        location=SpectrumLocation.BEHIND_SHIELD,
        shielding=ShieldingDescriptor(
            material="aluminium",
            areal_density_g_cm2=thickness_g_cm2,
        ),
        transformation=TransformationStep(
            name="secondary_protons_omitted",
            version="1",
            parameters=(("thickness_g_cm2", f"{thickness_g_cm2:.17g}"),),
        ),
    )


def _total_model(
    *,
    input_model: str,
    include_nonelastic_survival: bool,
    include_secondary_protons: bool,
) -> str:
    survival = (
        "proton_nonelastic_survival_included"
        if include_nonelastic_survival
        else "proton_nonelastic_survival_not_included"
    )
    secondary = (
        "secondary_protons_included"
        if include_secondary_protons
        else "secondary_protons_not_included"
    )

    return (
        f"{input_model}+{ERB_PROTON_AL_SHIELDING_MODEL}+"
        f"{ERB_PROTON_AL_CENTERED_SPHERICAL_SHELL}+"
        f"{survival}+{secondary}+{ERB_PROTON_AL_NO_HIDDEN_4PI}"
    )


def _electron_model(*, input_model: str) -> str:
    return (
        f"{input_model}+{ERB_ELECTRON_AL_SHIELDING_MODEL}+"
        f"{ERB_PROTON_AL_CENTERED_SPHERICAL_SHELL}+"
        f"{ERB_ELECTRON_AL_NO_BREMSSTRAHLUNG_TRANSPORT}+"
        f"{ERB_ELECTRON_AL_NO_SECONDARY_PARTICLES}+"
        f"{ERB_PROTON_AL_NO_HIDDEN_4PI}"
    )


def _linear_incident_bins(spectrum: Spectrum1D) -> Spectrum1D:
    """Conserve AP9 particle counts before sampling the secondary response.

    Split each active interval at least twice, capping the panel width at
    the mean spacing up to the first zero after the last positive sample.
    Only the response is approximated: a line's mean equals its midpoint.
    """
    edges = [spectrum.x[0]]
    centers = []
    means = []
    last = max((i for i, y in enumerate(spectrum.y) if y > 0), default=-1)
    end = min(last + 1, len(spectrum.x) - 1)
    step = (spectrum.x[end] - spectrum.x[0]) / end if end else None
    for a, b, low, high in zip(spectrum.x, spectrum.x[1:], spectrum.y, spectrum.y[1:]):
        count = max(2, ceil((b - a) / step)) if step and b <= spectrum.x[end] else 2
        for i in range(count):
            right = b if i + 1 == count else a + (b - a) * (i + 1) / count
            centers.append((edges[-1] + right) / 2)
            weight = (i + 0.5) / count
            means.append((1 - weight) * low + weight * high)
            edges.append(right)
    return derive_spectrum(
        spectrum,
        x=tuple(centers),
        y=tuple(means),
        bin_edges=tuple(edges),
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        transformation=TransformationStep(
            name="irene_secondary_incident_intervals",
            version="1",
            parameters=(
                ("source_integration", "exact_piecewise_linear"),
                ("response_quadrature", "midpoint_at_least_two_per_active_interval"),
                ("active_mean_spacing_mev", str(step) if step else "no_positive_samples"),
            ),
        ),
    )


def calculate_erb_proton_shielding_spectrum(
    *,
    spectrum: Spectrum1D,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
    include_nonelastic_survival: bool = True,
    include_secondary_protons: bool = True,
    survival_integration_steps: int = 64,
    secondary_depth_steps: int = 24,
) -> ErbProtonShieldingResult:
    """Calculate ERB proton primary, survived primary, secondary and total spectra.

    This function performs only proton energy-spectrum shielding through a
    centered spherical aluminium shell. It does not calculate electron transport,
    bremsstrahlung, dose or SEE.
    """

    if not isfinite(thickness_g_cm2):
        msg = "ERB proton shielding thickness must be finite."
        raise ValueError(msg)

    if thickness_g_cm2 < 0.0:
        msg = "ERB proton shielding thickness must be non-negative."
        raise ValueError(msg)

    _validate_erb_proton_spectrum(spectrum)

    split_source = (
        thickness_g_cm2 > 0.0
        and spectrum.ordinate_basis is SpectrumOrdinateBasis.POINT_SAMPLE
        and bool(spectrum.transformation_chain)
        and any(
            (key, "linear_adaptive_midpoints") in spectrum.transformation_chain[-1].parameters
            for key in ("irene_secondary_source", "irene_secondary_fallback")
        )
    )
    window = (
        ap9_exit_window(spectrum.x, tables.proton_al_range, thickness_g_cm2)
        if split_source else None
    )

    primary = shield_proton_spectrum_primary_through_al(
        spectrum=spectrum,
        table=tables.proton_al_range,
        thickness_g_cm2=thickness_g_cm2,
        output_energy_centers_mev=window.centers if window else None,
        output_bin_edges_mev=window.edges if window else None,
        reconstruct_bins=spectrum.bin_edges is not None,
    )

    if include_nonelastic_survival:
        primary_survived = apply_proton_nonelastic_survival_to_primary_spectrum(
            spectrum=spectrum,
            stopping_table=tables.proton_al_range,
            cross_section_table=tables.al27_nonelastic_xs,
            thickness_g_cm2=thickness_g_cm2,
            integration_steps=survival_integration_steps,
            output_energy_centers_mev=window.centers if window else None,
            output_bin_edges_mev=window.edges if window else None,
            reconstruct_bins=spectrum.bin_edges is not None,
        )
    else:
        primary_survived = primary

    if include_secondary_protons and thickness_g_cm2 > 0.0 and tables.mission_gl4 is not None:
        secondary = tables.mission_gl4.secondary(spectrum, primary_survived, thickness_g_cm2)
    elif include_secondary_protons:
        secondary = calculate_secondary_proton_spectrum_through_al(
            incident_spectrum=_linear_incident_bins(spectrum) if split_source else spectrum,
            output_energy_centers_mev=window.centers if window else None,
            output_bin_edges_mev=window.edges if window else None,
            stopping_table=tables.proton_al_range,
            kernel=tables.secondary_proton_kernel,
            thickness_g_cm2=thickness_g_cm2,
            depth_steps=secondary_depth_steps,
        )
        if split_source:
            secondary = mark_spectrum_incomplete(
                secondary, "AP9 secondary midpoint response: incident quadrature not certified."
            )
    else:
        secondary = _zero_spectrum_like(
            primary_survived,
            model=f"{spectrum.model}+secondary_protons_not_included",
            thickness_g_cm2=thickness_g_cm2,
        )

    total = combine_primary_and_secondary_proton_spectra(
        primary=primary_survived,
        secondary=secondary,
        model=_total_model(
            input_model=spectrum.model,
            include_nonelastic_survival=include_nonelastic_survival,
            include_secondary_protons=include_secondary_protons,
        ),
    )
    if thickness_g_cm2 > 0.0:
        omitted_reasons: list[str] = []
        if not include_nonelastic_survival:
            omitted_reasons.append(ERB_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON)
        if not include_secondary_protons:
            omitted_reasons.append(ERB_PROTON_SECONDARY_OMITTED_REASON)
        if omitted_reasons:
            total = mark_spectrum_incomplete(total, *omitted_reasons)

    return ErbProtonShieldingResult(
        primary=primary,
        primary_survived=primary_survived,
        secondary=secondary,
        total=total,
        thickness_g_cm2=thickness_g_cm2,
        nonelastic_survival=include_nonelastic_survival,
        secondary_protons=include_secondary_protons,
    )


def calculate_erb_proton_shielding_product(
    *,
    product: SpectrumProduct,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
    include_nonelastic_survival: bool = True,
    include_secondary_protons: bool = True,
    survival_integration_steps: int = 64,
    secondary_depth_steps: int = 24,
) -> SpectrumProduct:
    """Calculate an ERB proton behind-shielding product from a source product."""

    validate_product_allowed_for_source(product=product, source=RadiationSource.ERB)
    _validate_erb_proton_spectrum(product.spectrum)

    result = calculate_erb_proton_shielding_spectrum(
        spectrum=product.spectrum,
        tables=tables,
        thickness_g_cm2=thickness_g_cm2,
        include_nonelastic_survival=include_nonelastic_survival,
        include_secondary_protons=include_secondary_protons,
        survival_integration_steps=survival_integration_steps,
        secondary_depth_steps=secondary_depth_steps,
    )

    source_label = product.label or product.kind.value
    label = f"{source_label} behind Al shield {thickness_g_cm2:g} g/cm^2"

    return SpectrumProduct(
        kind=product.kind,
        spectrum=result.total,
        label=label,
    )


def calculate_erb_electron_shielding_spectrum(
    *,
    spectrum: Spectrum1D,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
) -> ErbElectronShieldingResult:
    """Calculate ERB primary electron spectrum behind aluminium shielding.

    This function applies only straight-ahead ESTAR CSDA transport through a
    centered spherical aluminium shell. It does not calculate bremsstrahlung,
    dose, SEE or secondary-particle transport.
    """

    if not isfinite(thickness_g_cm2):
        msg = "ERB electron shielding thickness must be finite."
        raise ValueError(msg)

    if thickness_g_cm2 < 0.0:
        msg = "ERB electron shielding thickness must be non-negative."
        raise ValueError(msg)

    _validate_erb_electron_spectrum(spectrum)

    electron_al_range = tables.electron_al_range
    if electron_al_range is None and thickness_g_cm2 > 0.0:
        msg = "ERB electron shielding requires an electron Al range table."
        raise ValueError(msg)

    # AE9's lower limit is an entrance limit. Electrons can exit below it.
    # Include the supported low-energy exit bins without adding any source
    # samples or changing the identity at zero shield.
    output_grid = None
    if (
        thickness_g_cm2 > 0.0
        and electron_al_range is not None
        and spectrum.bin_edges is None
        and spectrum.transformation_chain
        and ("irene_electron_exit_grid", "include_lower_range_table_knots")
        in spectrum.transformation_chain[-1].parameters
    ):
        lower = tuple(x for x in electron_al_range.energy_mev if x < spectrum.x[0])
        output_grid = lower + spectrum.x

    primary = shield_electron_spectrum_primary_through_al(
        spectrum=spectrum,
        table=electron_al_range,
        output_energy_mev=output_grid,
        thickness_g_cm2=thickness_g_cm2,
        model=_electron_model(input_model=spectrum.model),
        reconstruct_bins=spectrum.bin_edges is not None,
    )
    if thickness_g_cm2 > 0.0:
        primary = mark_spectrum_incomplete(
            primary,
            ERB_ELECTRON_AL_NO_BREMSSTRAHLUNG_TRANSPORT,
            ERB_ELECTRON_AL_NO_SECONDARY_PARTICLES,
        )

    return ErbElectronShieldingResult(
        primary=primary,
        thickness_g_cm2=thickness_g_cm2,
    )


def calculate_erb_electron_shielding_product(
    *,
    product: SpectrumProduct,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
) -> SpectrumProduct:
    """Calculate an ERB electron behind-shielding product from a source product."""

    validate_product_allowed_for_source(product=product, source=RadiationSource.ERB)
    _validate_erb_electron_spectrum(product.spectrum)

    result = calculate_erb_electron_shielding_spectrum(
        spectrum=product.spectrum,
        tables=tables,
        thickness_g_cm2=thickness_g_cm2,
    )

    source_label = product.label or product.kind.value
    label = f"{source_label} behind Al shield {thickness_g_cm2:g} g/cm^2"

    return SpectrumProduct(
        kind=product.kind,
        spectrum=result.primary,
        label=label,
    )


__all__ = [
    "ERB_ELECTRON_AL_NO_BREMSSTRAHLUNG_TRANSPORT",
    "ERB_ELECTRON_AL_NO_SECONDARY_PARTICLES",
    "ERB_ELECTRON_AL_SHIELDING_MODEL",
    "ERB_PROTON_AL_CENTERED_SPHERICAL_SHELL",
    "ERB_PROTON_AL_NO_HIDDEN_4PI",
    "ERB_PROTON_AL_SHIELDING_MODEL",
    "ERB_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON",
    "ERB_PROTON_SECONDARY_OMITTED_REASON",
    "ErbElectronShieldingResult",
    "ErbProtonShieldingResult",
    "calculate_erb_electron_shielding_product",
    "calculate_erb_electron_shielding_spectrum",
    "calculate_erb_proton_shielding_product",
    "calculate_erb_proton_shielding_spectrum",
]
