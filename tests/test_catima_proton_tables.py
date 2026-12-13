"""Numerical controls for the default offline CATIMA proton pair."""
from __future__ import annotations

from math import isclose, nextafter

import pytest

from radar.erb.irene import AP9_MEV
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_proton_si_let_table,
    proton_table_identity,
)


def test_pinned_pair_keeps_kinetic_energy_basis_and_sum_in_milligrams():
    al = load_normative_proton_al_range_table()
    si = load_normative_proton_si_let_table()
    assert al.energy_mev == si.energy_mev
    assert (al.energy_mev[0], al.energy_mev[-1]) == (0.09, 100_000.)
    assert proton_table_identity() == (
        "catima:proton:v1:al:0783f1091b05c8a98465fbba591a912702ac69e1541cf0e5ab3570f99b36ac7c"
        ":si:7459f3f2e76e675d44e9c57fb6e284d8a65cb44583cbf50c3c8085461346dce7"
    )
    for e, n, s in zip(si.let_electronic_mev_cm2_mg, si.let_nuclear_mev_cm2_mg,
                       si.let_total_mev_cm2_mg, strict=True):
        assert e > 0 and n > 0 and s > e
        assert isclose(s, e+n, rel_tol=5e-16)
    for endpoint in (nextafter(0.09, 0.), nextafter(100_000., 100_001.)):
        with pytest.raises(ValueError, match="outside"):
            si.total_let_at_energy(endpoint)
        with pytest.raises(ValueError, match="outside"):
            al.range_at_energy(endpoint)


def test_catima_support_includes_ap9_outer_bin_edges():
    al = load_normative_proton_al_range_table()
    si = load_normative_proton_si_let_table()
    edges = log_bin_edges_from_centers(AP9_MEV)
    assert edges[0] < AP9_MEV[0] == 0.1
    for edge in (edges[0], edges[-1]):
        assert al.range_at_energy(edge) > 0
        assert si.electronic_let_at_energy(edge) > 0


@pytest.mark.parametrize("energy, path, stopping, silicon, nuclear", [
    # Native per-particle checks: CSDA g/cm² and stopping MeV cm²/g.
    (0.1, 0.000250968268624, 457.411672675, 564.129926850, 0.85691927277),
    (100., 10.0051636359, 5.68112184625, 5.84073982707, 0.00221114913451),
    (10_000., 5751.62107917, 1.76824907044, 1.82903102115, 3.11396904234e-5),
    (100_000., 50232.9299931, 2.15227501081, 2.22384207706, 3.56537899625e-6),
])
def test_absolute_catima_nodes(energy, path, stopping, silicon, nuclear):
    al = load_normative_proton_al_range_table()
    si = load_normative_proton_si_let_table()
    i = si.energy_mev.index(energy)
    assert al.range_at_energy(energy) == pytest.approx(path, rel=1e-10)
    assert al.stopping_at_energy(energy) == pytest.approx(stopping, rel=1e-10)
    assert si.let_electronic_mev_cm2_mg[i]*1000 == pytest.approx(silicon, rel=1e-10)
    assert si.let_nuclear_mev_cm2_mg[i]*1000 == pytest.approx(nuclear, rel=1e-10, abs=0)


def test_all_csda_intervals_follow_reciprocal_stopping_and_linear_inverse():
    al = load_normative_proton_al_range_table()
    for lo, hi in zip(al.energy_mev, al.energy_mev[1:]):
        mid = (lo + hi) / 2
        a, b = al.range_at_energy(lo), al.range_at_energy(hi)
        assert al.range_at_energy(mid) == pytest.approx((a+b)/2, rel=1e-14)
        assert al.energy_at_range((a+b)/2) == pytest.approx(mid, rel=1e-14)
        assert abs(al.stopping_at_energy(mid)*(b-a)/(hi-lo) - 1) < 0.001
