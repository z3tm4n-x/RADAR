"""Adversarial controls for the 4.10.3 LET audit."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_ion_let410 as audit
from scripts.check_let_independent410 import channel_counts, preimages


@pytest.fixture
def grid():
    edges = np.unique(np.r_[audit.DEFAULT_HZE_LET_EDGES, audit.STANDARD, 30023.8 / 1000.])
    fine = np.unique(np.r_[edges, edges[:-1] + np.diff(edges) / 2, audit.PROBES])
    return audit.Grids(edges, fine)


def test_missing_cut_midpoint_or_turn_fails(grid):
    with pytest.raises(ValueError, match="base"):
        audit.Grids(grid.edges[grid.edges != 5.], grid.fine)
    with pytest.raises(ValueError, match="refined"):
        audit.Grids(grid.edges, grid.fine[grid.fine != 30.])
    with pytest.raises(ValueError, match="refined"):
        audit.Grids(grid.edges, np.delete(grid.fine, 1))
    rows = [SimpleNamespace(material_z=14, stopping_electronic_mev_cm2_g=s)
            for s in (1000., 30023.8, 5000., 40000.)]
    assert audit.si_limits(rows, grid.edges, 26) == (1., 40.)
    with pytest.raises(ValueError, match="extremum"):
        audit.si_limits(rows, grid.edges[grid.edges != 30023.8 / 1000.], 26)


def test_branches_and_plateau_are_counted_once(monkeypatch):
    # L rises, remains on a bin edge, falls and rises again. A flat source
    # supplies one particle per unit energy. Upper bin also owns the plateau.
    rows = [
        SimpleNamespace(material_z=14, energy_mev_per_nucleon=e,
                        stopping_electronic_mev_cm2_g=1000 * level)
        for e, level in enumerate((0., 2., 2., 0., 2.), start=1)
    ]
    monkeypatch.setattr("scripts.check_let_independent410.al_preimages",
                        lambda rows, guard, depths, e: [e])
    spans = preimages(rows, None, [0.], np.array([0., 1., 2., 3.]))[0.]
    counts = channel_counts([1., 5.], [1., 1.], spans, 3)
    np.testing.assert_array_equal(counts, [1.5, 1.5, 1.])


def test_same_number_of_ions_does_not_imply_same_shape(grid):
    fine = np.diff(grid.fine)
    counts = grid.collapse(fine)
    stats = audit.metrics(counts, fine, "flat", grid)
    assert stats["shape"] == pytest.approx(0., abs=1e-14)
    assert stats["halves"] == pytest.approx(0., abs=1e-14)
    with pytest.raises(ValueError, match="distribution"):
        audit.metrics(counts[::-1], fine, "reversed", grid)


def test_threshold_inside_bin_is_not_a_fraction_of_its_width(grid):
    # Entire mass in a single subinterval immediately below L=30.
    fine = np.zeros(len(grid.fine) - 1)
    fine[np.searchsorted(grid.fine, 30.) - 1] = 1.
    counts = grid.collapse(fine)
    density = counts / np.diff(grid.edges)
    rerun = fine / np.diff(grid.fine)
    probes = {r["threshold"]: r for r in audit.tails(density, fine, fine, {}, rerun, grid)}
    assert probes[10.]["exact"] == pytest.approx(probes[10.]["histogram"])
    assert probes[30.]["exact"] == 0.
    assert probes[30.]["relative"] is None
    assert probes[30.]["histogram"] > 0.
    assert audit.metrics(counts, fine, "one-sided", grid)["halves"] == pytest.approx(0.5)

    # Moving that mass over the threshold preserves the native histogram.
    shifted = np.roll(fine, 1)
    np.testing.assert_array_equal(grid.collapse(shifted), counts)
    with pytest.raises(ValueError, match="refined T=30"):
        list(audit.tails(density, fine, fine, {}, shifted / np.diff(grid.fine), grid))
