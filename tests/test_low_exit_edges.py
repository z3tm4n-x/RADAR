"""Only generated low-energy edges may be dropped at the join."""

from math import inf, nextafter

import pytest

from radar.erb.model import AE8_AP8_PROTON_ENERGIES_MEV
from radar.shielding.output_grid import MIN_EXIT_MEV, extend_low_edges
from radar.shielding.proton_al import log_bin_edges_from_centers, resolve_proton_output_bin_edges
from radar.shielding.proton_windows import native_exit_window


def test_ap8_log_exit_preserves_native_intervals_and_has_strict_interior_centers():
    samples = AE8_AP8_PROTON_ENERGIES_MEV
    native = log_bin_edges_from_centers(samples)
    window = native_exit_window(samples)
    assert window.edges[0] == MIN_EXIT_MEV
    assert window.edges[-len(native):] == native
    assert window.centers[-len(samples):] == samples
    assert resolve_proton_output_bin_edges(window.centers, window.edges) == window.edges


def test_generated_prefix_requires_space_for_one_float_but_does_not_snap_nearby_edges():
    node = 0.1
    adjacent = nextafter(node, inf)
    farther = nextafter(adjacent, inf)
    assert node not in extend_low_edges((adjacent, 1.0))
    assert extend_low_edges((farther, 1.0))[-3:] == (node, farther, 1.0)
    # Never repair invalid user-provided bins.
    original = (node, adjacent, 1.0)
    assert extend_low_edges(original)[-3:] == original
    with pytest.raises(ValueError, match="strictly inside"):
        resolve_proton_output_bin_edges((node, 0.5), original)
