"""Controls for the SEP orbit replay; no private data or long propagation needed."""

import numpy as np
import pytest

from radar.core.project import MissionConfig
from radar.sep.model import OstSepModel, SepModelInput, ost_sep_table_ions
from scripts.check_cosrad_ratios410 import normalized_cutoff
from scripts.check_sep_orbit410 import (
    ACTIVE,
    AQ,
    K,
    SYMBOL,
    WOLF,
    check_access,
    external,
    parameters,
    unpack,
)


@pytest.mark.parametrize(
    "year, years, expected, q",
    [
        (2009, 1, 1.1502, 0.1),
        (2020, 10, 96.1146, 0.01),
        (2020, 10, 96.1146, 0.1),
        (2026, 10, 81.0162, 0.01),
        (2026, 10, 81.0162, 0.1),
        (2026, 5, 33.1452, 0.1),
        (2026, 5, 33.1452, 0.05),
    ],
)
def test_both_statistics_and_both_branches_all_active_species(year, years, expected, q):
    n, params = parameters(year, years, q)
    assert n == pytest.approx(expected, rel=1e-14)
    grid = (1.0, 2.0, 4.0, 7.0, 10.0, 14.0, 18.0, 30.0, 100.0, 1_000.0, 10_000.0)
    monthly = tuple(WOLF[(y - 2020) % 11] for y in range(year, year + years) for _ in range(12))
    model = OstSepModel(
        energy_grid_mev=grid,
        monthly_smoothed_wolf_numbers=monthly,
        hze_energy_grid_mev_per_nucleon=grid,
    )
    mission = MissionConfig(year, years, sep_exceedance_probability=q)
    spectra = unpack(model.calculate(SepModelInput(mission)).products)
    for (z, mode), (x, y) in spectra.items():
        np.testing.assert_allclose(y, external(z, x, mode, params), rtol=3e-14, atol=0)
        ratio = y[grid.index(30.0)] / spectra[1, mode][1][grid.index(30.0)]
        assert ratio == pytest.approx(K[z], rel=2e-14, abs=0)


def test_control_table_keeps_abundance_zeros_out_of_transport():
    records = ost_sep_table_ions()
    assert [r.z for r in records] == list(range(2, 29))
    for ion in records:
        assert (SYMBOL[ion.z], AQ[ion.z], K[ion.z]) == (
            ion.symbol,
            ion.mass_to_charge,
            ion.relative_abundance,
        )
    assert set(range(1, 29)) - set(ACTIVE) == {3, 4, 5}
    with pytest.raises(ValueError, match="control rows"):
        parameters(2009, 1, 0.05)


def test_single_access_cell_is_reported_but_unpaired_zero_is_never_allowed():
    access = np.array([0.0, 0.5])
    source = np.array([10.0, 2.0])
    y = access * source
    result = check_access(y + [0.0, 1e-8], source, access, 1e-8, "one cell")
    assert result["above_1e_minus9"] == 1
    assert result["cell_fraction"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="unpaired"):
        check_access(y + [1e-30, 0.0], source, access, 1e-8, "zero")
    with pytest.raises(ValueError, match="more than one"):
        check_access(y + [0.0, 1e-6], source, access, 1e-8, "many cells")


def test_cosrad_ratio_hypothesis_preserves_zero_and_does_not_extrapolate():
    table = np.array([[0.1, 0.0], [1.0, 0.2], [4.0, 0.8]])
    v = normalized_cutoff(table, np.array([0.5, 1.0, 2.0, 4.0, 5.0]))
    np.testing.assert_allclose(v, [0.0, 0.25, 0.5, 1.0, np.nan])
    with pytest.raises(ValueError):
        normalized_cutoff(table[::-1], np.array([1.0]))
