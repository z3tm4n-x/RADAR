"""Independent checks for the electron 4.10.2 channel audit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from radar.erb.shielding import calculate_erb_electron_shielding_spectrum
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
    assert row["low_10_50_kev"] > 0
    assert row["below_window"] <= row["low_10_50_kev"]
    counts = np.asarray(out.y) * np.diff(out.bin_edges)
    counts[1] += 0.5 * counts[0]
    counts[0] *= 0.5
    corrupt = replace(out, y=tuple(counts / np.diff(out.bin_edges)))
    assert corrupt.integral_conserved() == pytest.approx(out.integral_conserved())
    with pytest.raises(ValueError, match="channel mismatch"):
        check_layer(source, table, 0.01, corrupt)
