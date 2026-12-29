"""Small analytical controls for the 4.10.2 proton audits."""

from types import SimpleNamespace

import numpy as np
import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumQuantity
from radar.core.units import Unit
from radar.shielding.resources import load_normative_shielding_tables
from scripts import check_protons_al410 as replay
from scripts.check_primary_al410 import AL_ATOMS_PER_GRAM_BARN, compare, counts, primary, project


@pytest.mark.parametrize("name", ["sep", "gcr", "ap8"])
def test_short_incident_grid_does_not_limit_the_automatic_exit_grid(name):
    source = Spectrum1D(
        x=(1.0, 3.0, 5.0), y=(1.0, 1.0, 1.0),
        x_unit=Unit.MEV, y_unit=Unit.DIFFERENTIAL_FLUENCE,
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE, particle=Particle.PROTON,
        source=RadiationSource.ERB if name == "ap8" else RadiationSource(name),
        model="short",
    )
    kwargs = dict(
        spectrum=source, tables=load_normative_shielding_tables(include_hze=False),
        thickness_g_cm2=0.01, include_secondary_protons=False,
    )
    result = replay.OPERATORS[name](**kwargs)
    assert result.total.bin_edges[0] == 0.01
    assert result.total.x[-3:] == source.x
    if name == "gcr":
        custom = (0.2, 1.0, 3.0)
        explicit = replay.OPERATORS[name](**kwargs, proton_output_energy_centers_mev=custom)
        assert explicit.total.x == custom


def test_point_segments_and_native_intervals_have_different_measures():
    cuts = [0, 1, 2, 2, 4, 5]
    binned = dict(edges=[1, 3, 4], y=[4, 1])
    points = dict(edges=None, x=[1, 3, 4], y=[2, 6, 1])
    np.testing.assert_array_equal(counts(binned, cuts), [0, 4, 0, 5, 0])
    np.testing.assert_array_equal(counts(points, cuts), [0, 3, 0, 8.5, 0])
    with pytest.raises(ValueError):
        counts(points, [0, 2, 1])


def test_survival_splits_a_channel_at_nonelastic_support():
    # R(E)=E, S=1, sigma=2 barns up to E=4. The entrance interval [2,6]
    # contributes half covered and half outside, not a single midpoint factor.
    table = SimpleNamespace(energy_mev=[1, 10], range_g_cm2=[1, 10], stopping_mev_cm2_g=[1, 1])
    xs = SimpleNamespace(mt=3, discontinuities=(), energy_mev=[1, 4], sigma_barn=[2, 2])
    tables = SimpleNamespace(proton_al_range=table, al27_nonelastic_xs=xs)
    incoming = dict(edges=None, x=[1, 6], y=[1, 1])
    parts, kept = project(incoming, 1, np.array([1.0, 5.0]), np.array([4.0]), tables)
    np.testing.assert_array_equal(parts, [1, 0, 4, 0])
    np.testing.assert_allclose(kept, [2 + 2 * np.exp(-2 * AL_ATOMS_PER_GRAM_BARN)], rtol=1e-14)


def test_stopping_subfloor_and_secondary_counts_are_distinct():
    # Unit density on [0.01, 2], R(E)=E, depth 1: the last 0.01 of
    # residual range below the table must not be assigned to stopped particles.
    table = SimpleNamespace(energy_mev=[0.01, 2], range_g_cm2=[0.01, 2], stopping_mev_cm2_g=[1, 1])
    xs = SimpleNamespace(mt=3, discontinuities=(), energy_mev=[0, 2], sigma_barn=[0, 0])
    tables = SimpleNamespace(proton_al_range=table, al27_nonelastic_xs=xs)
    source = dict(edges=[0.01, 2.0], y=[1.0])
    layer = dict(
        depth=1, edges=[0.01, 2.0], x=[0.5], primary=[0.99 / 1.99], survived=[0.99 / 1.99],
        secondary=[0.3 / 1.99], total=[1.29 / 1.99],
    )
    row = primary(source, layer, tables)
    assert row["stopped"] == pytest.approx(0.99)
    assert row["below_table"] == pytest.approx(0.01)
    assert row["inside"] == pytest.approx(0.99)
    assert row["balance_error"] < 1e-14
    with pytest.raises(ValueError, match="balance"):
        primary(source, dict(layer, total=layer["primary"]), tables)


def test_same_integral_does_not_hide_wrong_channel():
    with pytest.raises(ValueError, match="areas"):
        compare(np.array([2.0, 1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="zero"):
        compare(np.array([1e-30, 1.0]), np.array([0.0, 1.0]))


def test_sum_excludes_unattenuated_primary_and_double_counting(monkeypatch):
    monkeypatch.setattr(replay, "_metadata", lambda *_: None)

    def spectrum(value):
        return SimpleNamespace(
            x=(2.0,), bin_edges=(0.01, 3.0), ordinate_basis="bin_average", y=(value,)
        )

    components = SimpleNamespace(
        primary=spectrum(8), primary_survived=spectrum(5), secondary=spectrum(2), total=spectrum(7)
    )
    replay.verify_components(None, components, 1.0)
    for wrong in (5, 9, 10, 15):
        components.total = spectrum(wrong)
        with pytest.raises(AssertionError):
            replay.verify_components(None, components, 1.0)
