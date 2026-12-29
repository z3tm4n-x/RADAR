"""Adversarial controls for the 4.10.3 LET audit."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_ion_let410 as audit
from scripts.check_let_independent410 import channel_counts, preimages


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


def test_same_number_of_ions_does_not_imply_same_shape():
    fine = np.diff(audit.FINE)
    counts = audit.collapse(fine, audit.EDGES)
    stats = audit.metrics(counts, fine, "flat")
    assert stats["shape"] == pytest.approx(0., abs=1e-14)
    assert stats["halves"] == pytest.approx(0., abs=1e-14)
    with pytest.raises(ValueError, match="distribution"):
        audit.metrics(counts[::-1], fine, "reversed")


def test_threshold_inside_bin_is_not_a_fraction_of_its_width():
    # Entire mass in a single subinterval immediately below L=30.
    fine = np.zeros(len(audit.FINE) - 1)
    fine[np.searchsorted(audit.FINE, 30.) - 1] = 1.
    counts = audit.collapse(fine, audit.EDGES)
    density = counts / np.diff(audit.EDGES)
    probes = {r["threshold"]: r for r in audit.tails(density, fine, fine, {}, fine)}
    assert probes[10.]["exact"] == pytest.approx(probes[10.]["histogram"])
    assert probes[30.]["exact"] == 0.
    assert probes[30.]["relative"] is None
    assert probes[30.]["histogram"] > 0.
    assert audit.metrics(counts, fine, "one-sided")["halves"] == pytest.approx(0.5)

    # Moving that mass over the threshold preserves the native histogram.
    shifted = np.roll(fine, 1)
    np.testing.assert_array_equal(audit.collapse(shifted, audit.EDGES), counts)
    with pytest.raises(ValueError, match="refined T=30"):
        list(audit.tails(density, fine, fine, {}, shifted))
