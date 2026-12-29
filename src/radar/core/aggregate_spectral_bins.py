"""Sum represented proton contributions on the union; HZE LET on the intersection.

A BIN_AVERAGE value is reconstructed as constant inside its *native* interval.
The output partitions on the exact union of in-domain edges, not linear
interpolation of bin centres. Only intervals lacking a representable centre
are coalesced by area for output. A partial proton sum is not an estimate
of any source outside its own window.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import frexp, fsum, isfinite, ldexp, nextafter

from radar.core.spectra import Spectrum1D
from radar.core.types import (
    AngularBasis,
    AssessmentMode,
    LetSpectrumRole,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit


@dataclass(frozen=True)
class SourceIntegral:
    """Audit the original finite support and its retained common-window weight."""

    source: RadiationSource
    lower: float
    upper: float
    full_integral: float
    common_integral: float


@dataclass(frozen=True)
class BinnedSourceSum:
    """A cross-source numerical table, deliberately not a one-source Spectrum1D."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    bin_edges: tuple[float, ...]
    input_integrals: tuple[SourceIntegral, ...]
    integral: float
    support_truncated: bool
    temporal_semantics: str
    coalesced_edge_count: int

    @property
    def coverage_intervals(self) -> tuple[tuple[float, float, tuple[str, ...]], ...]:
        """Exact numeric support, even if a sub-ULP boundary was merged for display."""
        bounds = sorted({e for r in self.input_integrals for e in (r.lower, r.upper)})
        return tuple(
            (a, b, tuple(sorted(r.source.value for r in self.input_integrals
                                if r.lower <= a and b <= r.upper)))
            for a, b in zip(bounds, bounds[1:])
        )


def _validate_contract(spectra: Sequence[Spectrum1D]) -> str:
    if not spectra:
        raise ValueError("A source roster is required.")
    first = spectra[0]
    protons = first.particle is Particle.PROTON
    if not protons and first.particle is not Particle.HZE:
        raise ValueError("Expected shielded proton energy or direct-ion HZE LET spectra.")
    expected = {RadiationSource.SEP, RadiationSource.GCR}
    if protons:
        expected.add(RadiationSource.ERB)
    if len(spectra) != len(expected) or {s.source for s in spectra} != expected:
        raise ValueError(
            "Expected one spectrum from each required source; missing/duplicate source."
        )
    mode = first.assessment_mode
    if mode not in (AssessmentMode.CUMULATIVE, AssessmentMode.PEAK):
        raise ValueError("An explicit cumulative or peak assessment mode is required.")
    for s in spectra:
        if s.ordinate_basis is not SpectrumOrdinateBasis.BIN_AVERAGE or s.bin_edges is None:
            raise ValueError("Summation requires native BIN_AVERAGE densities and explicit edges.")
        if s.bin_edges[0] < 0:
            raise ValueError("Kinetic energy and LET bins must be nonnegative.")
        if (
            s.location is not SpectrumLocation.BEHIND_SHIELD
            or s.shielding is None
            or first.shielding is None
            or s.shielding.material.strip().lower() not in {"al", "aluminium", "aluminum"}
            or s.shielding.areal_density_g_cm2 != first.shielding.areal_density_g_cm2
        ):
            raise ValueError("Sum requires spectra behind the same aluminium shield.")
        if s.angular_basis is not AngularBasis.OMNIDIRECTIONAL_4PI:
            raise ValueError("Sum requires omnidirectional spectra.")
        if s.assessment_mode is not mode or s.mission_duration_s != first.mission_duration_s:
            raise ValueError("Assessment mode and mission duration must agree across sources.")
        if mode is AssessmentMode.CUMULATIVE:
            if s.mission_duration_s is None or s.temporal_basis is not TemporalBasis.MISSION_TOTAL:
                raise ValueError("Cumulative spectra require a common positive mission duration.")
            quantity = (
                SpectrumQuantity.DIFFERENTIAL_FLUENCE
                if protons
                else SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE
            )
            unit = Unit.DIFFERENTIAL_FLUENCE if protons else Unit.DIFFERENTIAL_LET_FLUENCE
        else:
            sep = s.source is RadiationSource.SEP
            if s.mission_duration_s is not None or s.temporal_basis is not (
                TemporalBasis.SEP_PEAK if sep else TemporalBasis.SOURCE_MAXIMUM
            ):
                raise ValueError(
                    "Expected the SEP peak or corresponding source maximum; no duration."
                )
            quantity = (
                SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX
                if sep
                else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
            )
            if not protons:
                quantity = SpectrumQuantity.LET_DIFFERENTIAL_FLUX
            unit = Unit.DIFFERENTIAL_FLUX if protons else Unit.DIFFERENTIAL_LET_FLUX
        if s.quantity is not quantity or s.y_unit is not unit:
            raise ValueError("Incompatible differential quantity or ordinate unit.")
        if protons:
            if (
                s.particle is not Particle.PROTON
                or s.axis_kind is not SpectrumAxisKind.KINETIC_ENERGY
                or s.x_unit is not Unit.MEV
                or s.let_role is not None
                or s.species is None
                or s.species.is_aggregate
                or (s.species.atomic_number, s.species.mass_number) != (1, 1)
            ):
                raise ValueError("Expected proton energy spectra in MeV.")
        elif (
            s.particle is not Particle.HZE
            or s.axis_kind is not SpectrumAxisKind.LINEAR_ENERGY_TRANSFER
            or s.x_unit is not Unit.LET
            or s.let_role is not LetSpectrumRole.HZE_DIRECT_ION
            or s.species is None
            or not s.species.is_aggregate
        ):
            raise ValueError("Only per-source aggregate direct-ion HZE LET spectra may be summed.")
    return (
        "mission_fluence_sum"
        if mode is AssessmentMode.CUMULATIVE
        else "sum_of_source_peak_envelopes"
    )


def _finite_sum(values: Iterable[float]) -> float:
    try:
        value = fsum(values)
    except OverflowError as exc:
        raise ValueError("The represented sum exceeds the finite numerical range.") from exc
    if not isfinite(value):
        raise ValueError("The represented sum exceeds the finite numerical range.")
    return value


def _source_ledger(s: Spectrum1D, low: float, high: float) -> SourceIntegral:
    edges = s.bin_edges
    assert edges is not None
    full = _finite_sum(v * (b - a) for v, a, b in zip(s.y, edges[:-1], edges[1:], strict=True))
    common = (
        full
        if (low, high) == (edges[0], edges[-1])
        else _finite_sum(
            v * (min(b, high) - max(a, low))
            for v, a, b in zip(s.y, edges[:-1], edges[1:], strict=True)
            if low < high and a < high and low < b
        )
    )
    return SourceIntegral(s.source, edges[0], edges[-1], full, common)


def _representable_groups(edges: tuple[float, ...]) -> tuple[int, ...]:
    # No epsilon: merge only if IEEE-754 has NO interior centre. Retain the
    # exact outer window; final short cells join the preceding interval.
    groups = [0]
    for i in range(1, len(edges)):
        if nextafter(edges[groups[-1]], edges[i]) < edges[i]:
            groups.append(i)
    if len(groups) < 2:
        raise ValueError("Common support has no representable bin centre.")
    groups[-1] = len(edges) - 1
    return tuple(groups)


def _weighted_density(value: float, width: float, span: float) -> float:
    # value * width / span, with neither a tiny area nor a tiny fraction
    # materialized as an intermediate. The mathematical value is <= value.
    if value == 0.0 or width == span:
        return value
    v, ve = frexp(value)
    w, we = frexp(width)
    s, se = frexp(span)
    return ldexp(v * w / s, ve + we - se)


def sum_shielded_spectral_bins(spectra: Sequence[Spectrum1D]) -> BinnedSourceSum:
    """Keep all represented proton densities; retain shared support for HZE.

    Under PEAK this is an envelope built from source-specific maxima, *not*
    a time-coincident maximum. Input incompleteness must be inherited by the
    caller; coverage of the numeric windows says nothing about physics outside
    the model. The reported integrals are of the represented bin-average data.
    """
    semantics = _validate_contract(spectra)
    edges_by_source = []
    for s in spectra:
        assert s.bin_edges is not None
        edges_by_source.append(s.bin_edges)
    low, high = max(e[0] for e in edges_by_source), min(e[-1] for e in edges_by_source)
    protons = spectra[0].particle is Particle.PROTON
    if not protons and not low < high:
        raise ValueError("The input source windows have no common positive-width support.")
    ledgers = tuple(_source_ledger(s, low, high) for s in spectra)
    truncated = not protons and any((r.lower, r.upper) != (low, high) for r in ledgers)
    coalesced = 0
    if all(e == edges_by_source[0] for e in edges_by_source):
        edges = edges_by_source[0]
        y = tuple(_finite_sum(row) for row in zip(*(s.y for s in spectra), strict=True))
        # Bin centres are labels only. Preserve the native ones when shared.
        native_x = spectra[0].x if all(s.x == spectra[0].x for s in spectra) else None
    else:
        native_x = None
        raw = tuple(sorted({e for es in edges_by_source for e in es if protons or low <= e <= high}))
        groups = _representable_groups(raw)
        edges = tuple(raw[i] for i in groups)
        coalesced = len(raw) - len(edges)
        densities = []
        for left in raw[:-1]:
            values = [
                s.y[bisect_right(es, left) - 1]
                for s, es in zip(spectra, edges_by_source, strict=True)
                if es[0] <= left < es[-1]
            ]
            # A contiguous histogram cannot represent a hole as an unknown value.
            if not values:
                raise ValueError("Gap in proton support: no source covers an energy interval.")
            densities.append(_finite_sum(values))
        y = tuple(
            densities[i]
            if j == i + 1
            else _finite_sum(
                _weighted_density(densities[k], raw[k + 1] - raw[k], raw[j] - raw[i])
                for k in range(i, j)
            )
            for i, j in zip(groups, groups[1:])
        )
        if any(not isfinite(value) for value in y):
            raise ValueError("The represented bin density exceeds the finite numerical range.")
    x = (
        native_x
        if native_x is not None
        else tuple(
            # The midpoint can round to an endpoint even for a representable cell.
            mid if a < (mid := a + (b - a) * 0.5) < b else nextafter(a, b)
            for a, b in zip(edges, edges[1:])
        )
    )
    integral = _finite_sum(v * (b - a) for v, a, b in zip(y, edges[:-1], edges[1:], strict=True))
    return BinnedSourceSum(x, y, edges, ledgers, integral, truncated, semantics, coalesced)
