"""Independent checks for the electron 4.10.2 channel audit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from radar.erb.shielding import calculate_erb_electron_shielding_spectrum
from radar.shielding.electron_al import shield_electron_spectrum_primary_through_al
from radar.shielding.resources import load_normative_electron_al_range_table
from scripts.check_belt_orbit410 import AXES, UNITS, belt_input
from scripts.check_electrons_al410 import check_layer, integrate


def test_cut_integrals_distinguish_histograms_and_linear_sources():
    cuts = np.array([0.0, 1.5, 2.5, 3.0, 4.0])
    bins = SimpleNamespace(bin_edges=(1, 2, 3), y=(2, 6))
    points = SimpleNamespace(bin_edges=None, x=(1, 2, 3), y=(0, 4, 8))
    np.testing.assert_array_equal(integrate(bins, cuts), [1, 4, 3, 0])
    np.testing.assert_array_equal(integrate(points, cuts), [0.5, 4, 3.5, 0])


@pytest.mark.parametrize("binned", [True, False])
def test_channel_transfer_and_corrupted_shape_at_constant_total(binned):
    points, _, bounds = AXES["electron"]
    x = np.sqrt(np.array(bounds[:-1]) * bounds[1:]) if binned else points
    rows = dict(
        x=x,
        y=np.ones(len(x)),
        edges=bounds if binned else None,
        support={},
        unit=UNITS["mission_fluence"],
    )
    source = belt_input(rows, "electron", "mission_fluence", binned)
    table = load_normative_electron_al_range_table()
    out = calculate_erb_electron_shielding_spectrum(
        spectrum=source,
        tables=SimpleNamespace(electron_al_range=table),
        thickness_g_cm2=0.01,
    ).primary
    row = check_layer(source, table, 0.01, out)
    assert out.bin_edges[0] == 0.01
    assert out.bin_edges[0] < out.x[0] < out.bin_edges[1]
    if binned:
        assert out.bin_edges[-len(bounds) :] == source.bin_edges
        assert out.x[-len(source.x) :] == source.x
        assert out.integral_over_bins(0.01, 0.05) == pytest.approx(row["low_10_50_kev"])
    else:
        # Previously AE9's first bin included a half-bin below ESTAR.
        old_centers = tuple(e for e in table.energy_mev if e < source.x[0]) + source.x
        old = shield_electron_spectrum_primary_through_al(
            spectrum=source, table=table, thickness_g_cm2=0.01, output_energy_mev=old_centers,
        )
        assert old.bin_edges[0] < 0.01
        assert out.bin_edges[1:] == old.bin_edges[1:]
        assert out.y[1:] == old.y[1:]
        assert out.y[0] * (out.bin_edges[1] - 0.01) == pytest.approx(
            old.y[0] * (old.bin_edges[1] - old.bin_edges[0])
        )
    assert row["low_10_50_kev"] > 0
    assert row["below_window"] == 0
    counts = np.asarray(out.y) * np.diff(out.bin_edges)
    counts[1] += 0.5 * counts[0]
    counts[0] *= 0.5
    corrupt = replace(out, y=tuple(counts / np.diff(out.bin_edges)))
    assert corrupt.integral_conserved() == pytest.approx(out.integral_conserved())
    with pytest.raises(ValueError, match="channel mismatch"):
        check_layer(source, table, 0.01, corrupt)
