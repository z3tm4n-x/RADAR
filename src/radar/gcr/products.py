"""GCR mission product aggregation policy."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Final

from radar.core.constants import GCR_REFERENCE_UPPER_BOUND_MEV_PER_NUCLEON
from radar.core.products import SpectrumProduct
from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.spectrum_ops import (
    derive_spectrum,
    integrate_differential_spectrum_finite_upper_bound,
)
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit

GCR_MISSION_PRODUCTS_MODEL_SUFFIX: Final[str] = "mission_products"
GCR_FINITE_DOMAIN_INTEGRATION_STEP: Final[str] = "gcr_finite_domain_integration"


@dataclass(frozen=True)
class GcrFluxTimeBin:
    """One time bin of a GCR differential flux spectrum."""

    spectrum: Spectrum1D
    duration_seconds: float

    def __post_init__(self) -> None:
        _validate_gcr_flux_spectrum(self.spectrum)

        if not isfinite(self.duration_seconds):
            msg = "GCR time-bin duration must be finite."
            raise ValueError(msg)

        if self.duration_seconds <= 0.0:
            msg = "GCR time-bin duration must be positive."
            raise ValueError(msg)


@dataclass(frozen=True)
class GcrMissionProducts:
    """Mission products derived from time-binned GCR flux spectra."""

    mean_flux: SpectrumProduct
    mean_integral_flux: SpectrumProduct
    maximum_flux: SpectrumProduct
    maximum_integral_flux: SpectrumProduct
    mission_fluence: SpectrumProduct
    mission_integral_fluence: SpectrumProduct

    @property
    def products(
        self,
    ) -> tuple[
        SpectrumProduct,
        SpectrumProduct,
        SpectrumProduct,
        SpectrumProduct,
        SpectrumProduct,
        SpectrumProduct,
    ]:
        """Return products in deterministic order."""

        return (
            self.mean_flux,
            self.mean_integral_flux,
            self.maximum_flux,
            self.maximum_integral_flux,
            self.mission_fluence,
            self.mission_integral_fluence,
        )

    def __post_init__(self) -> None:
        if self.mean_flux.kind is not RadiationProductKind.MEAN_FLUX:
            msg = "GCR mean-flux product kind must be MEAN_FLUX."
            raise ValueError(msg)

        if self.mean_integral_flux.kind is not RadiationProductKind.MEAN_FLUX:
            msg = "GCR mean-integral-flux product kind must be MEAN_FLUX."
            raise ValueError(msg)

        if self.maximum_flux.kind is not RadiationProductKind.MAXIMUM_FLUX:
            msg = "GCR maximum-flux product kind must be MAXIMUM_FLUX."
            raise ValueError(msg)

        if self.maximum_integral_flux.kind is not RadiationProductKind.MAXIMUM_FLUX:
            msg = "GCR maximum-integral-flux product kind must be MAXIMUM_FLUX."
            raise ValueError(msg)

        if self.mission_fluence.kind is not RadiationProductKind.MISSION_FLUENCE:
            msg = "GCR mission-fluence product kind must be MISSION_FLUENCE."
            raise ValueError(msg)

        if self.mission_integral_fluence.kind is not RadiationProductKind.MISSION_FLUENCE:
            msg = "GCR mission-integral-fluence product kind must be MISSION_FLUENCE."
            raise ValueError(msg)


def _validate_gcr_flux_spectrum(spectrum: Spectrum1D) -> None:
    if spectrum.source is not RadiationSource.GCR:
        msg = "GCR mission aggregation input spectrum source must be GCR."
        raise ValueError(msg)

    if spectrum.particle not in (Particle.PROTON, Particle.HZE):
        msg = "GCR mission aggregation supports only proton and HZE spectra."
        raise ValueError(msg)

    if spectrum.quantity is not SpectrumQuantity.DIFFERENTIAL_FLUX:
        msg = "GCR mission aggregation input spectrum quantity must be differential flux."
        raise ValueError(msg)

    if spectrum.y_unit not in (
        Unit.DIFFERENTIAL_FLUX,
        Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY,
    ):
        msg = "GCR mission aggregation input spectrum unit must be differential flux."
        raise ValueError(msg)

    if spectrum.x_unit not in (Unit.MEV, Unit.MEV_PER_NUCLEON, Unit.GEV_PER_NUCLEON):
        msg = "GCR mission aggregation input energy grid must be in MeV or GeV/nucleon."
        raise ValueError(msg)


def _validate_matching_bins(time_bins: tuple[GcrFluxTimeBin, ...]) -> None:
    if not time_bins:
        msg = "GCR mission aggregation requires at least one time bin."
        raise ValueError(msg)

    reference = time_bins[0].spectrum

    for time_bin in time_bins[1:]:
        spectrum = time_bin.spectrum

        if spectrum.x != reference.x:
            msg = "GCR time-binned spectra must share the same energy grid."
            raise ValueError(msg)

        if spectrum.x_unit is not reference.x_unit:
            msg = "GCR time-binned spectra must share the same energy unit."
            raise ValueError(msg)

        if spectrum.particle is not reference.particle:
            msg = "GCR time-binned spectra must share the same particle group."
            raise ValueError(msg)

        if spectrum.source is not reference.source:
            msg = "GCR time-binned spectra must share the same source."
            raise ValueError(msg)


def _akl_time_summary(spectra: tuple[Spectrum1D, ...]) -> Spectrum1D:
    """Replace the first bin's V.13 parameters with all-bin statistics."""

    reference = spectra[0]
    if len(spectra) == 1:
        return reference

    guard = "ost_akl_gamma_zeroing_guard_active"
    rows = [
        dict(step.parameters)
        for spectrum in spectra
        for step in spectrum.transformation_chain
        if step.name == "gcr_source_spectrum"
        and any(key == guard for key, _ in step.parameters)
    ]
    if not rows:
        return reference
    if len(rows) != len(spectra):
        raise ValueError("GCR time bins have incomplete or inconsistent AKL time metadata.")
    return summarize_akl_times(reference, rows)


def summarize_akl_times(reference: Spectrum1D, rows: list[dict[str, str]]) -> Spectrum1D:
    """Keep the original first-bin trace except for the time-dependent V.13 fields."""
    guard = "ost_akl_gamma_zeroing_guard_active"
    fields = ("ost_akl_years_from_cycle_start", "ost_akl_effective_years", "ost_akl_gamma")
    if any(
        row[guard] not in ("true", "false") or not all(key in row for key in fields)
        or row.get("ost_akl_time_policy") != rows[0].get("ost_akl_time_policy")
        for row in rows
    ):
        raise ValueError("GCR time bins have incomplete or inconsistent AKL time metadata.")

    step = next(s for s in reference.transformation_chain if s.name == "gcr_source_spectrum")
    summary = dict(step.parameters)
    for key in fields:
        del summary[key]
        values = [float(row[key]) for row in rows]
        summary[f"{key}_min"] = f"{min(values):.17g}"
        summary[f"{key}_max"] = f"{max(values):.17g}"
    guarded = sum(row[guard] == "true" for row in rows)
    summary[guard] = str(guarded > 0).lower()
    summary["ost_akl_gamma_zeroing_guard_bin_count"] = str(guarded)
    chain = tuple(
        replace(step, parameters=tuple(summary.items()))
        if step.name == "gcr_source_spectrum" else step
        for step in reference.transformation_chain
    )
    return replace(reference, transformation_chain=chain)


def _combined_time_bin_reference(time_bins: tuple[GcrFluxTimeBin, ...]) -> Spectrum1D:
    """Merge input status and references even from zero or non-maximum bins."""

    spectra = tuple(time_bin.spectrum for time_bin in time_bins)
    reasons = tuple(
        dict.fromkeys(reason for spectrum in spectra for reason in spectrum.incomplete_reasons)
    )
    completeness: SpectrumCompleteness | None
    if reasons or any(
        spectrum.completeness is SpectrumCompleteness.INCOMPLETE for spectrum in spectra
    ):
        completeness = SpectrumCompleteness.INCOMPLETE
    elif all(spectrum.completeness is SpectrumCompleteness.COMPLETE for spectrum in spectra):
        completeness = SpectrumCompleteness.COMPLETE
    else:
        # Legacy unknown status must not become complete because of bin order.
        completeness = None
    references = tuple(
        spectrum.model_reference for spectrum in spectra if spectrum.model_reference is not None
    )
    return derive_spectrum(
        _akl_time_summary(spectra),
        completeness=completeness,
        incomplete_reasons=reasons,
        additional_document_refs=tuple(
            dict.fromkeys(ref for reference in references for ref in reference.document_refs)
        ),
        additional_dataset_refs=tuple(
            dict.fromkeys(ref for reference in references for ref in reference.dataset_refs)
        ),
    )


def _product_spectrum(
    *,
    reference: Spectrum1D,
    values: tuple[float, ...],
    y_unit: Unit,
    quantity: SpectrumQuantity,
    model_component: str,
    temporal_basis: TemporalBasis,
    assessment_mode: AssessmentMode | None,
    mission_duration_s: float | None,
    time_bin_count: int,
) -> Spectrum1D:
    return derive_spectrum(
        reference,
        y=values,
        y_unit=y_unit,
        quantity=quantity,
        model=f"{reference.model}:{GCR_MISSION_PRODUCTS_MODEL_SUFFIX}:{model_component}",
        temporal_basis=temporal_basis,
        assessment_mode=assessment_mode,
        mission_duration_s=mission_duration_s,
        transformation=TransformationStep(
            name=GCR_MISSION_PRODUCTS_MODEL_SUFFIX,
            version="3",
            parameters=(
                ("aggregation", model_component),
                ("time_bin_count", str(time_bin_count)),
                ("input_provenance_policy", "all_bins_including_zero_and_nonmaximum_bins"),
            ),
        ),
    )


def integrate_gcr_product(
    spectrum: Spectrum1D,
    *,
    upper_energy_bound: float,
    after_penetration: bool = False,
) -> tuple[tuple[float, ...], TransformationStep]:
    """Use the same finite-domain rule before and after geomagnetic access."""
    x, y = spectrum.x, spectrum.y
    if (
        spectrum.particle is Particle.PROTON
        and spectrum.x_unit is Unit.MEV
        and x[-1] == upper_energy_bound == GCR_REFERENCE_UPPER_BOUND_MEV_PER_NUCLEON
    ):
        if spectrum.ordinate_basis is not SpectrumOrdinateBasis.POINT_SAMPLE or x[0] <= 0.0:
            raise ValueError("GCR proton integration requires point samples at positive energies.")
        # A sampled 100 GeV endpoint closes the support. Sum the same linear
        # segments as transport, once from the right, with no terminal tail.
        integrals = [0.0] * len(x)
        for i in range(len(x) - 2, -1, -1):
            integrals[i] = integrals[i + 1] + 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i])
        values = tuple(integrals)
        rule = "piecewise_linear_finite_domain"
        version = "3" if after_penetration else "2"
    else:
        values = integrate_differential_spectrum_finite_upper_bound(
            energies=x,
            differential_values=y,
            upper_energy_bound=upper_energy_bound,
            context="GCR geomagnetic penetration" if after_penetration else "GCR",
        )
        rule = "local_power_law_finite_domain"
        version = "2" if after_penetration else "1"

    return values, TransformationStep(
        name=(
            "differential_to_integral_after_geomagnetic_penetration"
            if after_penetration
            else GCR_FINITE_DOMAIN_INTEGRATION_STEP
        ),
        version=version,
        parameters=(
            ("integration", rule),
            ("upper_energy_bound", f"{upper_energy_bound:.17g}"),
            ("upper_energy_bound_unit", spectrum.x_unit.value),
        ),
    )


def _integral_product_spectrum(
    *,
    reference: Spectrum1D,
    differential: Spectrum1D,
    y_unit: Unit,
    quantity: SpectrumQuantity,
    model_component: str,
    temporal_basis: TemporalBasis,
    assessment_mode: AssessmentMode | None,
    mission_duration_s: float | None,
    upper_energy_bound: float,
    time_bin_count: int,
) -> Spectrum1D:
    values, step = integrate_gcr_product(differential, upper_energy_bound=upper_energy_bound)
    integral = _product_spectrum(
        reference=reference,
        values=values,
        y_unit=y_unit,
        quantity=quantity,
        model_component=model_component,
        temporal_basis=temporal_basis,
        assessment_mode=assessment_mode,
        mission_duration_s=mission_duration_s,
        time_bin_count=time_bin_count,
    )
    return derive_spectrum(integral, transformation=step)


def calculate_gcr_mission_products(
    time_bins: tuple[GcrFluxTimeBin, ...],
    *,
    upper_energy_bound: float | None = None,
) -> GcrMissionProducts:
    """Aggregate time-binned GCR flux spectra into mission products.

    Policy:
        MEAN_FLUX = time-weighted mean flux.
        MAXIMUM_FLUX = pointwise maximum flux.
        MISSION_FLUENCE = time integral of flux in seconds.
    """

    _validate_matching_bins(time_bins)

    return products_from_rates(
        reference=_combined_time_bin_reference(time_bins),
        rates=tuple(b.spectrum.y for b in time_bins),
        durations=tuple(b.duration_seconds for b in time_bins),
        upper_energy_bound=upper_energy_bound,
    )


def products_from_rates(
    *,
    reference: Spectrum1D,
    rates: tuple[tuple[float, ...], ...],
    durations: tuple[float, ...],
    upper_energy_bound: float | None = None,
) -> GcrMissionProducts:
    """Reduce validated rows with a single shared axis and all-bin provenance."""
    time_bin_count = len(rates)
    if not rates or len(durations) != time_bin_count or len(rates[0]) != len(reference.x):
        raise ValueError("GCR rates do not match time bins or the source grid.")
    finite_upper_energy_bound = (
        reference.x[-1] if upper_energy_bound is None else upper_energy_bound
    )
    total_duration_seconds = sum(durations)
    differential_flux_unit = (
        Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
        if reference.x_unit is Unit.MEV_PER_NUCLEON
        else Unit.DIFFERENTIAL_FLUX
    )
    differential_fluence_unit = (
        Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY
        if reference.x_unit is Unit.MEV_PER_NUCLEON
        else Unit.DIFFERENTIAL_FLUENCE
    )

    # Keep Python's chronological sum of per-bin products, including its rounding.
    mission_fluence_values = tuple(
        sum(v * dt for v, dt in zip(column, durations, strict=True))
        for column in zip(*rates, strict=True)
    )
    mean_flux_values = tuple(v / total_duration_seconds for v in mission_fluence_values)
    maximum_flux_values = tuple(map(max, zip(*rates, strict=True)))

    mean_flux_spectrum = _product_spectrum(
        reference=reference,
        values=mean_flux_values,
        y_unit=differential_flux_unit,
        quantity=SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
        model_component="mean_flux",
        temporal_basis=TemporalBasis.MEAN_INTERNAL,
        assessment_mode=None,
        mission_duration_s=None,
        time_bin_count=time_bin_count,
    )
    mean_integral_flux_spectrum = _integral_product_spectrum(
        reference=reference,
        differential=mean_flux_spectrum,
        y_unit=Unit.INTEGRAL_FLUX,
        quantity=SpectrumQuantity.MEAN_INTEGRAL_FLUX,
        model_component="mean_integral_flux",
        temporal_basis=TemporalBasis.MEAN_INTERNAL,
        assessment_mode=None,
        mission_duration_s=None,
        upper_energy_bound=finite_upper_energy_bound,
        time_bin_count=time_bin_count,
    )
    maximum_flux_spectrum = _product_spectrum(
        reference=reference,
        values=maximum_flux_values,
        y_unit=differential_flux_unit,
        quantity=SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
        model_component="maximum_flux",
        temporal_basis=TemporalBasis.SOURCE_MAXIMUM,
        assessment_mode=AssessmentMode.PEAK,
        mission_duration_s=None,
        time_bin_count=time_bin_count,
    )
    maximum_integral_flux_spectrum = _integral_product_spectrum(
        reference=reference,
        differential=maximum_flux_spectrum,
        y_unit=Unit.INTEGRAL_FLUX,
        quantity=SpectrumQuantity.MAXIMUM_INTEGRAL_FLUX,
        model_component="maximum_integral_flux",
        temporal_basis=TemporalBasis.SOURCE_MAXIMUM,
        assessment_mode=AssessmentMode.PEAK,
        mission_duration_s=None,
        upper_energy_bound=finite_upper_energy_bound,
        time_bin_count=time_bin_count,
    )
    mission_fluence_spectrum = _product_spectrum(
        reference=reference,
        values=mission_fluence_values,
        y_unit=differential_fluence_unit,
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        model_component="mission_fluence",
        temporal_basis=TemporalBasis.MISSION_TOTAL,
        assessment_mode=AssessmentMode.CUMULATIVE,
        mission_duration_s=total_duration_seconds,
        time_bin_count=time_bin_count,
    )
    mission_integral_fluence_spectrum = _integral_product_spectrum(
        reference=reference,
        differential=mission_fluence_spectrum,
        y_unit=Unit.INTEGRAL_FLUENCE,
        quantity=SpectrumQuantity.INTEGRAL_FLUENCE,
        model_component="mission_integral_fluence",
        temporal_basis=TemporalBasis.MISSION_TOTAL,
        assessment_mode=AssessmentMode.CUMULATIVE,
        mission_duration_s=total_duration_seconds,
        upper_energy_bound=finite_upper_energy_bound,
        time_bin_count=time_bin_count,
    )

    return GcrMissionProducts(
        mean_flux=SpectrumProduct(
            kind=RadiationProductKind.MEAN_FLUX,
            spectrum=mean_flux_spectrum,
            label=f"GCR {reference.particle.value} mean flux",
        ),
        mean_integral_flux=SpectrumProduct(
            kind=RadiationProductKind.MEAN_FLUX,
            spectrum=mean_integral_flux_spectrum,
            label=f"GCR {reference.particle.value} mean integral flux",
        ),
        maximum_flux=SpectrumProduct(
            kind=RadiationProductKind.MAXIMUM_FLUX,
            spectrum=maximum_flux_spectrum,
            label=f"GCR {reference.particle.value} maximum flux",
        ),
        maximum_integral_flux=SpectrumProduct(
            kind=RadiationProductKind.MAXIMUM_FLUX,
            spectrum=maximum_integral_flux_spectrum,
            label=f"GCR {reference.particle.value} maximum integral flux",
        ),
        mission_fluence=SpectrumProduct(
            kind=RadiationProductKind.MISSION_FLUENCE,
            spectrum=mission_fluence_spectrum,
            label=f"GCR {reference.particle.value} mission fluence",
        ),
        mission_integral_fluence=SpectrumProduct(
            kind=RadiationProductKind.MISSION_FLUENCE,
            spectrum=mission_integral_fluence_spectrum,
            label=f"GCR {reference.particle.value} mission integral fluence",
        ),
    )


__all__ = [
    "GCR_MISSION_PRODUCTS_MODEL_SUFFIX",
    "GCR_FINITE_DOMAIN_INTEGRATION_STEP",
    "GcrFluxTimeBin",
    "GcrMissionProducts",
    "calculate_gcr_mission_products",
]
