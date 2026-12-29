"""Independent, synthetic witnesses; no CATIMA bundle or orbit caches needed."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_ions_al410 as audit
from scripts.check_ions_al410 import al_preimages, channel_counts, channel_stats, check_channels
from scripts.check_let_independent410 import preimages


def row(e, electronic, target=13, radiative=0.0):
    return SimpleNamespace(
        material_z=target,
        mass_parameter_u=4.0,
        energy_mev_per_nucleon=e,
        stopping_electronic_mev_cm2_g=electronic,
        stopping_nuclear_mev_cm2_g=0.0,
        stopping_radiative_mev_cm2_g=radiative,
    )


def test_whole_ion_mass_and_one_sided_stopping_at_radiative_boundary():
    grid = np.array([49990.0, 50000.0, 50005.0, 50010.0])
    rows = [row(e, 4.0, radiative=4.0 if e > 50000 else 0.0) for e in grid]
    guard = row(50000, 4.0, radiative=4.0)
    # A/S = 1 to the left, 1/2 to the right; clamp the last branch to the grid.
    roots = al_preimages(rows, guard, [3.0], np.array([49992, 49999, 50000, 50006]))
    np.testing.assert_allclose(roots[0], [49995, 50004, 50006, 50010], rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="Al domain"):
        al_preimages(rows, guard, [3.0], np.array([49989]))


def test_shifted_bins_clip_at_source_limits_and_integrate_the_kink():
    x = np.array([1.0, 2.0, 4.0])
    y = np.array([0.0, 2.0, 0.0])
    bounds = np.array([1.5, 3.0, 5.0, 5.0])
    expected = channel_counts(x, y, (bounds, np.arange(3)), 3)
    np.testing.assert_array_equal(expected, [2.25, 0.5, 0.0])
    # Same integral but wrong energy allocation (or a one-sided zero).
    for incorrect in ([2.0, 0.75, 0.0], [2.25, 0.0, 0.5]):
        with pytest.raises(ValueError, match="Z=2"):
            check_channels(expected, np.array(incorrect), channel_stats(), "Z=2")


def test_shared_range_inversion_keeps_both_let_branches():
    rows = [row(e, 4.0) for e in (1, 2, 3)]
    rows.extend(row(e, v, target=14) for e, v in [(1, 1000), (2, 3000), (3, 1000)])
    points, bins = preimages(rows, None, [0.25], [0, 2, 4])[0.25]
    np.testing.assert_allclose(points, [1.25, 1.75, 2.75, 3.0])
    np.testing.assert_array_equal(bins, [0, 1, 0])


def test_archived_energy_verification_uses_widths_and_ion_identity(monkeypatch):
    case = SimpleNamespace(key="test", depths=(1.0,))
    monkeypatch.setattr(audit, "IONS", {"sep": {2}})
    edges = np.array([1.0, 2.0, 4.0])
    roots = np.array([2.0, 3.0, 4.0])
    values = np.array([1.0, 0.5])
    ledger = dict(
        dataset_ref=f"catima-runtime:sha256:{audit.DEFAULT_CATIMA_SHA256};Z=2",
        represented_integral=2.0,
    )

    def tables(data, cfg):
        return (
            {("sep", 2): (edges, np.ones(3))},
            {("sep", 2, 1.0): (np.array([1.5, 3.0]), values, edges)},
            {("sep", 1.0): {2: ledger}},
        )

    monkeypatch.setattr(audit, "tables", tables)

    def check():
        return list(audit.verify({"program_version": "test"}, case, {(2, 1.0): (edges, roots)}))

    assert check()[0]["max_l1"] == 0
    ledger["dataset_ref"] = ledger["dataset_ref"].replace("Z=2", "Z=6")
    with pytest.raises(ValueError, match="Z=2"):
        check()
