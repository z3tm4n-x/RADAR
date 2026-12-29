"""Binwise analytic oracles for point-sampled and bin-average spectra.

The answers below are integrals in energy, not estimates from energy centres,
output histograms, production interpolators or tables. They apply equally to
flux and fluence: the map has no time or solid-angle factor.
"""
from math import inf, nextafter, ulp

import pytest

from radar.shielding.point_let import map_binned_source_to_let, map_point_source_to_let


@pytest.mark.parametrize("scale", (1., 1e-26, 1e18))
def test_bin_density_jumps_on_both_branches_and_truncated_let_window(scale: float) -> None:
    # L(E) = min(E, 8-E) on [1,7]. On [2,2.5) the preimages are
    # [2,2.5] and [5.5,6], total 0.5*(2+4). On [2.5,3.5) both
    # preimages contain jumps: 0.5*(2+10) + 0.5*(10+4).
    out = map_binned_source_to_let(
        energy_edges=(0., 3., 5., 9.), ordinates=(2*scale, 10*scale, 4*scale),
        table_energy=(1., 4., 7.), table_let=(1., 4., 1.), let_edges=(2., 2.5, 3.5),
    )
    assert out.counts == pytest.approx((3*scale, 13*scale), rel=5e-14, abs=0)
    assert out.source_integral == pytest.approx(42*scale, rel=5e-14, abs=0)
    assert out.supported_integral == pytest.approx(32*scale, rel=5e-14, abs=0)
    assert out.outside_table_integral == pytest.approx(10*scale, rel=5e-14, abs=0)
    assert out.below_let_integral == pytest.approx(6*scale, rel=5e-14, abs=0)
    assert out.above_let_integral == pytest.approx(10*scale, rel=5e-14, abs=0)


def test_binned_plateaus_on_internal_and_final_edges_are_owned_once() -> None:
    out = map_binned_source_to_let(
        energy_edges=(0., 1., 2., 3.), ordinates=(1., 4., 5.),
        table_energy=(0., 1., 2., 3.), table_let=(2., 2., 3., 3.), let_edges=(1., 2., 3.),
    )
    assert out.counts == (0., 10.)
    assert out.source_integral == out.mapped_integral


@pytest.mark.parametrize("values", ((), (1., 2.), (-1.,), (inf,)))
def test_bin_averages_require_one_finite_nonnegative_density_per_interval(
    values: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError):
        map_binned_source_to_let(
            energy_edges=(1., 3.), ordinates=values, table_energy=(1., 3.),
            table_let=(1., 3.), let_edges=(1., 3.),
        )


@pytest.mark.parametrize("factor", (1.0, 1e-30, 2e18))
def test_fold_and_both_windows_have_independent_binwise_counts(factor: float) -> None:
    # j(E)=2E-1 on [1,9]; its primitive is E^2-E. Si covers [2,8].
    # L rises from 1 to 5 on [2,4] and descends from 5 to 1 on [4,8].
    # The first bin receives [2.5,3] + [6,7], the next [3,3.5] + [5,6].
    out = map_point_source_to_let(
        energy=(1., 3., 7., 9.), ordinates=tuple(factor*v for v in (1., 5., 13., 17.)),
        table_energy=(2., 4., 8.), table_let=(1., 5., 1.), let_edges=(2., 3., 4.),
    )
    assert out.counts == pytest.approx((14.25*factor, 12.75*factor), rel=5e-14, abs=0)
    assert out.mapped_integral == pytest.approx(27*factor, rel=5e-14, abs=0)
    assert out.source_integral == pytest.approx(72*factor, rel=5e-14, abs=0)
    assert out.supported_integral == pytest.approx(54*factor, rel=5e-14, abs=0)
    assert out.outside_table_integral == pytest.approx(18*factor, rel=5e-14, abs=0)
    assert out.below_let_integral == pytest.approx(15.75*factor, rel=5e-14, abs=0)
    assert out.above_let_integral == pytest.approx(11.25*factor, rel=5e-14, abs=0)


def test_overlap_without_any_source_node_in_table_is_not_empty() -> None:
    # j(E)=E, L(E)=8-E in Si [3,7]. No source sample falls inside Si.
    out = map_point_source_to_let(
        energy=(1., 11.), ordinates=(1., 11.), table_energy=(3., 7.),
        table_let=(5., 1.), let_edges=(1., 2., 4., 5.),
    )
    assert out.counts == pytest.approx((6.5, 10., 3.5), rel=5e-14, abs=0)
    assert out.supported_integral == pytest.approx(20.)
    assert out.outside_table_integral == pytest.approx(40.)


@pytest.mark.parametrize("extra_nodes", (False, True))
def test_source_kinks_and_redundant_knots_preserve_each_let_band(extra_nodes: bool) -> None:
    # Piecewise j goes 1 -> 5 -> 0 -> 6. With L(E)=E the primitive splits
    # at E=3,4 even though both kinks are inside the second output bin.
    energy: tuple[float, ...] = (1., 3., 4., 7.)
    values: tuple[float, ...] = (1., 5., 0., 6.)
    table: tuple[float, ...] = (1., 7.)
    if extra_nodes:
        energy, values = (1., 2., 3., 3.5, 4., 6., 7.), (1., 3., 5., 2.5, 0., 4., 6.)
        table = (1., 1.75, 4.5, 7.)
    out = map_point_source_to_let(
        energy=energy, ordinates=values, table_energy=table, table_let=table,
        let_edges=(1., 2., 4.5, 6., 7.),
    )
    assert out.counts == pytest.approx((2., 6.75, 3.75, 5.), rel=5e-14, abs=0)
    assert out.mapped_integral == pytest.approx(17.5)


def test_refinement_converges_per_bin_and_tail_to_analytic_curved_source() -> None:
    # Continuous reference j=E², triangular L(E)=3-|E-3| on [1,5].
    # Integrate E³/3 on [1,2]+[4,5], [2,2.5]+[3.5,4] and [2.5,3.5].
    # All preimages land on knots. The linear interpolant of E² exceeds
    # the exact integral by h²/6 per unit E-length on every complete cell.
    exact = (68/3, 115/12, 109/12)
    for n in (8, 16, 32):
        h = 4/n
        energy = tuple(1+i*h for i in range(n+1))
        out = map_point_source_to_let(
            energy=energy, ordinates=tuple(e**2 for e in energy),
            table_energy=(1., 3., 5.), table_let=(1., 3., 1.), let_edges=(1., 2., 2.5, 3.),
        )
        for observed, true_count, width in zip(out.counts, exact, (2., 1., 1.), strict=True):
            assert observed - true_count == pytest.approx(width*h*h/6, rel=5e-12, abs=0)
        # Number above L>=2 on the original continuous spectrum, plus the
        # same independent quadrature error from two units of energy width.
        assert sum(out.counts[1:]) == pytest.approx(56/3 + 2*h*h/6, rel=5e-14)


def test_plateaus_go_to_one_bin_with_last_edge_inclusive() -> None:
    # A plateau has nonzero measure; the half-open bin convention matters.
    # Constant j=2. L plateaus at the first edge, then the interior edge,
    # then the last edge. They must be counted once each.
    out = map_point_source_to_let(
        energy=(1., 6.), ordinates=(2., 2.), table_energy=(1., 2., 3., 4., 5., 6.),
        table_let=(2., 2., 3., 3., 4., 4.), let_edges=(2., 3., 4.),
    )
    assert out.counts == (4., 6.)
    assert out.below_let_integral == out.above_let_integral == 0.


@pytest.mark.parametrize("table", ((0.25, 0.75), (0.25, 1.), (3., 4.), (4., 5.)))
def test_touching_or_disjoint_energy_support_has_no_count(table: tuple[float, float]) -> None:
    out = map_point_source_to_let(
        energy=(1., 3.), ordinates=(1., 5.), table_energy=table, table_let=(3., 2.),
        let_edges=(1., 2., 3.),
    )
    assert out.counts == (0., 0.)
    assert out.source_integral == out.outside_table_integral == 6.
    assert out.supported_integral == out.below_let_integral == out.above_let_integral == 0.


def test_tiny_losses_are_integrated_not_subtracted_from_large_totals() -> None:
    energy = (1., 2., 3., 4., 5.)
    out = map_point_source_to_let(
        energy=energy, ordinates=(1e-120, 1e-120, 1e-120, 1e120, 1e120),
        table_energy=(2., 5.), table_let=(2., 5.), let_edges=(3., 4., 5.),
    )
    # Each lost interval is length 1 and has the same tiny constant density;
    # its mass is far below one ULP of the total.
    assert out.outside_table_integral == pytest.approx(1e-120, rel=5e-14, abs=0)
    assert out.below_let_integral == pytest.approx(1e-120, rel=5e-14, abs=0)
    assert out.above_let_integral == 0.
    assert out.counts == pytest.approx((0.5e120, 1e120), rel=5e-14, abs=0)


@pytest.mark.parametrize("descending", (False, True))
def test_split_between_adjacent_representable_energy_nodes(descending: bool) -> None:
    # E=lo+h/2 cannot be stored as an absolute binary64 number. However a
    # half-cell integral is entirely representable in local coordinates.
    lo = 128.0
    hi = nextafter(lo, inf)
    h = hi - lo
    out = map_point_source_to_let(
        energy=(lo, hi), ordinates=(2., 6.), table_energy=(lo, hi),
        table_let=(3., 1.) if descending else (1., 3.), let_edges=(1., 2., 3.),
    )
    wanted = (2.5*h, 1.5*h) if descending else (1.5*h, 2.5*h)
    assert out.counts == pytest.approx(wanted, rel=5e-14, abs=0)
    assert out.mapped_integral == 4*h


@pytest.mark.parametrize("descending", (False, True))
def test_adjacent_float_let_bins_do_not_require_midpoint_labels(descending: bool) -> None:
    lo = 1.0
    mid = nextafter(lo, inf)
    hi = nextafter(mid, inf)
    out = map_point_source_to_let(
        energy=(1., 3.), ordinates=(1., 3.), table_energy=(1., 3.),
        table_let=(hi, lo) if descending else (lo, hi), let_edges=(lo, mid, hi),
    )
    assert out.counts == pytest.approx((2.5, 1.5) if descending else (1.5, 2.5),
                                       rel=5e-14, abs=0)


@pytest.mark.parametrize("descending", (False, True))
def test_refining_energy_cannot_create_a_let_plateau_at_a_threshold(descending: bool) -> None:
    # L is *strictly* monotone throughout its one Si cell, reaching the
    # threshold only at one endpoint. Rounding L separately at each extra
    # source knot would fabricate a plateau and place finite mass above it.
    threshold = nextafter(1., inf)
    for energy in ((1., 3.), (1., 1.5, 2., 2.5, 3.)):
        out = map_point_source_to_let(
            energy=energy, ordinates=(1.,)*len(energy), table_energy=(1., 3.),
            table_let=(threshold, 1.) if descending else (1., threshold),
            let_edges=(0., threshold, 2.),
        )
        assert out.counts == (2., 0.)


@pytest.mark.parametrize("descending", (False, True))
def test_tiny_threshold_band_is_not_cancelled_at_end_of_segment(descending: bool) -> None:
    # dL/dE has magnitude 8. This bin is one LET ULP wide, well below an
    # energy ULP near either end. Its mass is nonetheless nonzero, including
    # on the descending branch where subtracting two fractions near 1 loses it.
    mid = nextafter(1., inf)
    out = map_point_source_to_let(
        energy=(1., 3.), ordinates=(1., 1.), table_energy=(1., 3.),
        table_let=(17., 1.) if descending else (1., 17.), let_edges=(1., mid, 17.),
    )
    assert out.counts[0] == pytest.approx((mid-1.) / 8., rel=5e-14, abs=0)
    assert out.counts[1] == pytest.approx(2., rel=5e-14, abs=0)


def test_nonzero_subnormal_ordinate_does_not_vanish_when_forming_mean() -> None:
    # A triangular point density rising from zero to one subnormal quantum.
    # Its area spans 512 quanta, although half the final ordinate rounds to zero.
    out = map_point_source_to_let(
        energy=(1., 1025.), ordinates=(0., ulp(0.)), table_energy=(1., 1025.),
        table_let=(1., 1.), let_edges=(0., 2.),
    )
    assert out.source_integral == out.counts[0] == 512*ulp(0.)


def test_representable_tail_count_survives_underflow_of_let_span_ratio() -> None:
    # 2 * 1e200 * (1e-70 / 1e280) = 2e-150; only the intermediate
    # dimensionless fraction underflows in binary64, not the physical count.
    out = map_point_source_to_let(
        energy=(1., 3.), ordinates=(1e200, 1e200), table_energy=(1., 3.),
        table_let=(0., 1e280), let_edges=(0., 1e-70, 1e280),
    )
    assert out.counts == pytest.approx((2e-150, 2e200), rel=5e-14, abs=0)


def test_finite_trapezoid_area_does_not_overflow_when_forming_mean() -> None:
    out = map_point_source_to_let(
        energy=(1., 1.25), ordinates=(1e308, 1e308), table_energy=(1., 1.25),
        table_let=(3., 3.), let_edges=(2., 4.),
    )
    assert out.source_integral == out.counts[0] == 2.5e307


@pytest.mark.parametrize(("field", "bad"), (
    ("energy", ()), ("energy", (1., 1.)), ("energy", (2., 1.)),
    ("table_energy", (1., inf)), ("table_let", (float("nan"), 2.)),
    ("table_let", (1.,)), ("let_edges", (0., 1., 1.)),
    ("let_edges", (1.,)), ("ordinates", (1., -1.)), ("ordinates", (1.,)),
))
def test_malformed_inputs_are_not_reported_as_zero_or_partial_counts(
    field: str, bad: tuple[float, ...],
) -> None:
    args: dict[str, tuple[float, ...]] = dict(
        energy=(1., 3.), ordinates=(2., 2.), table_energy=(1., 3.),
        table_let=(1., 3.), let_edges=(1., 3.),
    )
    args[field] = bad
    with pytest.raises(ValueError):
        map_point_source_to_let(**args)
