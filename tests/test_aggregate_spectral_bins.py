from dataclasses import replace
from fractions import Fraction
import json
from itertools import permutations
from math import inf, nextafter

import pytest

from radar.aggregate_outputs import aggregate_output_table
from radar.core.aggregate_spectral_bins import sum_shielded_spectral_bins
from radar.core.products import SpectrumProduct
from radar.core.spectra import ParticleSpecies, ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AngularBasis,
    AssessmentMode,
    LetSpectrumRole,
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit


def _input(source, edges, y, *, peak=False, hze=False):
    if hze:
        quantity = (
            SpectrumQuantity.LET_DIFFERENTIAL_FLUX
            if peak
            else SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE
        )
    elif peak:
        quantity = (
            SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX
            if source is RadiationSource.SEP
            else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
        )
    else:
        quantity = SpectrumQuantity.DIFFERENTIAL_FLUENCE
    if hze:
        unit = Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE
    else:
        unit = Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE
    temporal = TemporalBasis.MISSION_TOTAL
    if peak:
        temporal = (
            TemporalBasis.SEP_PEAK
            if source is RadiationSource.SEP
            else TemporalBasis.SOURCE_MAXIMUM
        )
    return Spectrum1D(
        x=tuple((a + b) / 2 for a, b in zip(edges, edges[1:])),
        y=tuple(y),
        bin_edges=tuple(edges),
        x_unit=Unit.LET if hze else Unit.MEV,
        y_unit=unit,
        quantity=quantity,
        particle=Particle.HZE if hze else Particle.PROTON,
        source=source,
        model="test-model",
        axis_kind=SpectrumAxisKind.LINEAR_ENERGY_TRANSFER
        if hze
        else SpectrumAxisKind.KINETIC_ENERGY,
        angular_basis=AngularBasis.OMNIDIRECTIONAL_4PI,
        temporal_basis=temporal,
        location=SpectrumLocation.BEHIND_SHIELD,
        species=ParticleSpecies("HZE", is_aggregate=True) if hze else ParticleSpecies("H", 1, 1),
        shielding=ShieldingDescriptor("aluminium", 0.1),
        assessment_mode=AssessmentMode.PEAK if peak else AssessmentMode.CUMULATIVE,
        mission_duration_s=None if peak else 3.0,
        completeness=SpectrumCompleteness.COMPLETE,
        let_role=LetSpectrumRole.HZE_DIRECT_ION if hze else None,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
    )


def _p(*, peak=False):
    return [
        _input(RadiationSource.SEP, (1.0, 3.0, 7.0), (2.0, 4.0), peak=peak),
        _input(RadiationSource.GCR, (2.0, 4.0, 8.0), (5.0, 8.0), peak=peak),
        _input(RadiationSource.ERB, (0.0, 2.5, 6.0), (6.0, 1.0), peak=peak),
    ]


def test_report_never_substitutes_primary_or_secondary_for_missing_total():
    spectra = _p()
    totals = [
        SpectrumProduct(RadiationProductKind.MISSION_FLUENCE, replace(
            s, model=f"{s.source.value}_proton_al_shielding_primary_survival_secondary"))
        for s in spectra
    ]
    primary = SpectrumProduct(RadiationProductKind.MISSION_FLUENCE, spectra[0])
    kwargs = dict(thickness=0.1, hze=False, mode=AssessmentMode.CUMULATIVE)
    mixed = aggregate_output_table(products=(*totals, primary), **kwargs)
    only = aggregate_output_table(products=totals, **kwargs)
    assert mixed == only and only.rows
    meta = dict(only.metadata)
    assert meta["completeness"] == "incomplete"
    assert meta["coverage_policy"] == "union_known_contributions_no_extrapolation"
    assert float(meta["integral_on_common_window"]) == 46.5
    assert float(meta["integral_on_union"]) == 80.5
    assert json.loads(meta["coverage_intervals_mev"])[-1] == {
        "lower": 7.0, "upper": 8.0, "sources": ["gcr"]
    }
    partial = aggregate_output_table(products=(primary, *totals[1:]), **kwargs)
    assert not partial.rows and dict(partial.metadata)["completeness"] == "incomplete"
    assert "sep: expected one" in dict(partial.metadata)["incomplete_reasons"]


@pytest.mark.parametrize("peak", [False, True])
def test_different_windows_do_not_zero_extend_or_scale_by_time(peak):
    inputs = _p(peak=peak)
    for roster in permutations(inputs):
        result = sum_shielded_spectral_bins(roster)
        assert result.bin_edges == (0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 6.0, 7.0, 8.0)
        assert result.y == (6.0, 8.0, 13.0, 8.0, 10.0, 13.0, 12.0, 8.0)
        assert result.integral == 80.5
        assert not result.support_truncated
        assert result.coalesced_edge_count == 0
        assert result.temporal_semantics == (
            "sum_of_source_peak_envelopes" if peak else "mission_fluence_sum"
        )
        ledgers = {item.source: item for item in result.input_integrals}
        assert (
            ledgers[RadiationSource.SEP].full_integral,
            ledgers[RadiationSource.SEP].common_integral,
        ) == (20.0, 14.0)
        assert (
            ledgers[RadiationSource.GCR].full_integral,
            ledgers[RadiationSource.GCR].common_integral,
        ) == (42.0, 26.0)
        assert (
            ledgers[RadiationSource.ERB].full_integral,
            ledgers[RadiationSource.ERB].common_integral,
        ) == (18.5, 6.5)
        assert sum(x.full_integral for x in result.input_integrals) == result.integral


@pytest.mark.parametrize("peak", [False, True])
def test_two_per_source_direct_ion_spectra_keep_native_grid(peak):
    inputs = [
        _input(s, (1.0, 4.0, 9.0), (1.0, 3.0), peak=peak, hze=True)
        for s in (RadiationSource.SEP, RadiationSource.GCR)
    ]
    inputs = [replace(s, x=(2.0, 6.0)) for s in inputs]
    r = sum_shielded_spectral_bins(inputs)
    assert r.x == (2.0, 6.0)
    assert r.y == (2.0, 6.0)
    assert r.bin_edges == (1.0, 4.0, 9.0)
    assert not r.support_truncated and r.integral == 36.0
    inputs[1] = replace(inputs[1], x=(2.1, 5.9), shielding=ShieldingDescriptor("Al", 0.1))
    assert sum_shielded_spectral_bins(inputs).x == (2.5, 6.5)


def test_bin_density_not_center_interpolation_and_stable_source_sum():
    inputs = [_input(s, (0.0, 1.0), (n,)) for s, n in zip(RadiationSource, (1e16, 1.0, 1.0))]
    assert sum_shielded_spectral_bins(inputs).y == (10000000000000002.0,)
    x = sum_shielded_spectral_bins([replace(s, y=(0.0,)) for s in inputs])
    assert x.y == (0.0,) and x.integral == 0.0 and not x.support_truncated


def _exact_area(s, low, high):
    edges = s.bin_edges
    return sum(
        Fraction(y) * max(0, min(Fraction(b), Fraction(high)) - max(Fraction(a), Fraction(low)))
        for a, b, y in zip(edges[:-1], edges[1:], s.y, strict=True)
    )


@pytest.mark.parametrize("split", [nextafter(2.0, inf), nextafter(4.0, -inf)])
def test_unrepresentably_narrow_output_cell_preserves_original_density_jump(split):
    # Neither the distance nor the discontinuity is snapped to zero. A narrow
    # cell lacking a binary64 centre is combined through its actual area.
    a = _input(RadiationSource.SEP, (1.0, 2.0, 4.0), (1.0, 11.0))
    b = _input(RadiationSource.GCR, (1.0, split, 6.0), (2.0**45, 0.0))
    c = _input(RadiationSource.ERB, (1.0, 4.0), (4.0,))
    out = sum_shielded_spectral_bins((a, b, c))
    assert out.coalesced_edge_count == 1
    # On the union there is a following bin even for a jump just below 4.
    assert out.bin_edges == (1.0, 2.0, split if split > 3 else 4.0, 6.0)
    assert not out.support_truncated
    for i, density in enumerate(out.y):
        lo, hi = out.bin_edges[i : i + 2]
        assert lo < out.x[i] < hi
        area = sum(_exact_area(s, lo, hi) for s in (a, b, c))
        assert density == pytest.approx(
            float(area / (Fraction(hi) - Fraction(lo))), rel=3e-16, abs=0
        )


def test_close_but_distinct_edges_not_merged_when_they_have_an_interior_float():
    split = nextafter(nextafter(2.0, inf), inf)
    a = _input(RadiationSource.SEP, (1.0, 2.0, 4.0), (1.0, 3.0))
    b = _input(RadiationSource.GCR, (1.0, split, 4.0), (5.0, 11.0))
    c = _input(RadiationSource.ERB, (1.0, 4.0), (2.0,))
    out = sum_shielded_spectral_bins((a, b, c))
    assert out.coalesced_edge_count == 0
    assert out.bin_edges == (1.0, 2.0, split, 4.0)
    assert out.x[1] == nextafter(2.0, inf)
    assert out.y == (8.0, 10.0, 16.0)


def test_tiny_common_interval_preserves_proton_union_and_exact_coverage():
    a = _input(RadiationSource.SEP, (1.0, nextafter(2.0, inf)), (2.0,))
    b = _input(RadiationSource.GCR, (2.0, 5.0), (2.0,))
    c = _input(RadiationSource.ERB, (1.0, 5.0), (2.0,))
    result = sum_shielded_spectral_bins((a, b, c))
    assert result.bin_edges == (1., 2., 5.)
    assert result.coverage_intervals[1] == (2., nextafter(2., inf), ("erb", "gcr", "sep"))


def test_touching_windows_are_supported_but_an_uncovered_gap_is_not_a_zero():
    a, b, c = _p()
    b = _input(b.source, (7., 8.), (5.,))
    assert sum_shielded_spectral_bins((a, b, c)).integral == 43.5
    with pytest.raises(ValueError, match="Gap"):
        sum_shielded_spectral_bins((a, _input(b.source, (8., 9.), (5.,)), c))


def test_hze_still_uses_only_common_let_range():
    a = _input(RadiationSource.SEP, (1., 3.), (2.,), hze=True)
    b = _input(RadiationSource.GCR, (2., 5.), (4.,), hze=True)
    result = sum_shielded_spectral_bins((a, b))
    assert result.bin_edges == (2., 3.) and result.y == (6.,)
    assert result.support_truncated


@pytest.mark.parametrize("peak", [False, True])
def test_eq350_zero_ap8_cannot_hide_high_energy_protons(peak):
    a = _input(RadiationSource.SEP, (1., 10000., 13000.), (0., 1.), peak=peak)
    b = _input(RadiationSource.GCR, (1., 10000., 80000.), (0., 2.), peak=peak)
    c = _input(RadiationSource.ERB, (0.1, 300.), (0.,), peak=peak)
    result = sum_shielded_spectral_bins((a, b, c))
    assert result.y == (0., 0., 0., 3., 2.)
    assert result.integral == 143000.
    assert all(r.common_integral == 0 for r in result.input_integrals)


def test_refuse_nonfinite_integral_or_sum():
    with pytest.raises(ValueError, match="finite"):
        sum_shielded_spectral_bins([_input(s, (1.0, 5.0), (1e308,)) for s in RadiationSource])
    with pytest.raises(ValueError, match="finite"):
        sum_shielded_spectral_bins([_input(s, (0.0, 1.0), (1e308,)) for s in RadiationSource])


@pytest.mark.parametrize(
    "changes",
    [
        {"ordinate_basis": SpectrumOrdinateBasis.POINT_SAMPLE, "bin_edges": None},
        {"location": SpectrumLocation.ON_ORBIT, "shielding": None},
        {"shielding": ShieldingDescriptor("Si", 0.1)},
        {"shielding": ShieldingDescriptor("aluminium", 0.2)},
        {"angular_basis": None},
        {"assessment_mode": AssessmentMode.PEAK, "mission_duration_s": None},
        {"mission_duration_s": 3.1},
        {"temporal_basis": TemporalBasis.MEAN_INTERNAL},
        {"x_unit": Unit.MEV_PER_NUCLEON},
        {"y_unit": Unit.DIFFERENTIAL_FLUX},
        {"quantity": SpectrumQuantity.INTEGRAL_FLUENCE},
        {"particle": Particle.ELECTRON},
        {"species": None},
        {"let_role": LetSpectrumRole.PROTON_DIAGNOSTIC},
    ],
)
def test_refuse_incompatible_proton_metadata(changes):
    a, b, c = _p()
    with pytest.raises(ValueError):
        sum_shielded_spectral_bins((a, replace(b, **changes), c))


@pytest.mark.parametrize(
    "changes",
    [
        {"let_role": LetSpectrumRole.HZE_SPECIES},
        {"let_role": LetSpectrumRole.MIXED_DIAGNOSTIC},
        {"species": ParticleSpecies("Fe", 26, 56)},
        {"particle": Particle.MIXED_ION},
        {"temporal_basis": TemporalBasis.SEP_PEAK},
    ],
)
def test_hze_source_aggregates_only(changes):
    a, b = [
        _input(s, (0.0, 2.0), (3.0,), hze=True, peak=True)
        for s in (RadiationSource.SEP, RadiationSource.GCR)
    ]
    with pytest.raises(ValueError):
        sum_shielded_spectral_bins((a, replace(b, **changes)))


def test_full_roster_required_not_silently_zero_or_double_counted():
    a, b, c = _p()
    for inputs in ((), (a, b), (a, b, b), (a, b, c, c)):
        with pytest.raises(ValueError, match="source|roster"):
            sum_shielded_spectral_bins(inputs)
