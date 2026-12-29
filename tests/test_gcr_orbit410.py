"""Short controls for 4.10.1: no archived data or external model needed."""

import json

import numpy as np
import pytest

from radar.core.types import SolarActivityLevel
from scripts.check_gcr_orbit410 import (
    IONS,
    SINGLE,
    check_nodes,
    experiments,
    history,
    measure,
    peak_bound,
    read_references,
    reduce_components,
    rigidity,
    unmodulated,
)
from scripts.check_ost_gcr_m1 import AKL, reference
from scripts.check_zh_m2 import MONTH, trajectory
from scripts.run_comparison410 import SCENARIOS


@pytest.mark.parametrize("year,years", [(2009, 1), (2020, 10), (2026, 10)])
def test_orbital_reference_matches_scalar_m1_away_from_jumps(year, years):
    grid = np.array([1.0, 30.0, 100.0, 500.0, 2000.0, 79400.0])
    assert SINGLE.keys() == AKL.keys()
    for ion in IONS:
        rates = history(ion, grid, year, years)
        indices = sorted({0, 6, 12 * years // 2, 12 * years - 1})
        expected = []
        for i in indices:
            cycle, m = divmod(12 * (year - 2020) + i, 132)
            expected.append(
                [
                    reference(ion, e, m, 25 + cycle, SolarActivityLevel.MEAN)[2:]
                    for e in grid.tolist()
                ]
            )
        np.testing.assert_allclose(
            np.stack(rates, axis=-1)[indices], expected, rtol=3e-13, atol=1e-305
        )


def test_peak_is_simultaneous_and_fluence_has_one_time_weight():
    parts = (
        np.array([[2.0, 1.0], [1.0, 4.0]]),
        np.array([[0.0, 2.0], [4.0, 0.0]]),
        np.array([[1.0, 2.0], [0.0, 0.0]]),
    )
    assert reduce_components(parts, "peak").tolist() == [[1.0, 1.0], [4.0, 2.0], [0.0, 2.0]]
    np.testing.assert_array_equal(
        reduce_components(parts, "fluence").sum(axis=0), np.array([8.0, 9.0]) * MONTH
    )
    with pytest.raises(ValueError):
        reduce_components(parts, "daily")


def test_separate_charge_and_model_zero():
    e = np.array([1.0, 10.0])
    np.testing.assert_allclose(rigidity(IONS[9], e, True) / rigidity(IONS[9], e), 20 / 2.02)
    assert not np.any(history(IONS[83], e, 2026, 10))
    with pytest.raises(ValueError):
        check_nodes(np.zeros(2), np.array([1e-35, 0.0]), "unexpected signal")


def test_refinement_distinguishes_cancellation_and_checks_both_ends():
    x = np.arange(1.0, 6.0)
    y = np.array([1.0, 2.0, 1.0, 0.0, 1.0])
    flags = []
    metrics = measure(x, y, x[::2], x, {"z": 2}, flags)
    assert metrics["change"] == 0
    assert metrics["absolute_change"] == 0.5
    assert metrics["nonzero_bins"] == metrics["flagged"] == len(flags) == 2
    assert sum(r["share"] for r in flags) == 0.5
    assert measure(x, np.zeros(5), x[::2], x)["change"] is None
    with pytest.raises(ValueError, match="one-sided"):
        measure(x, np.array([0.0, 1.0, 0.0, 1.0, 1.0]), x[::2], x)
    with pytest.raises(ValueError, match="nested"):
        measure(x, y, x[::2], x[1:])


def test_sensitivity_only_drops_nek_for_co_and_ni():
    grid = np.array([1.0, 100.0])
    rates = np.ones((2, 2))
    sky = np.ones((2, 1))
    for z in (26, 27, 28, 29):
        ion = IONS[z - 1]
        rows = list(
            experiments(
                dict(mode="peak"),
                ion,
                grid,
                rates[0],
                ion[2:],
                (rates, rates, 0 * rates),
                rates / 2,
                rates,
                sky,
            )
        )
        d = {r["trial"]: r for r in rows}
        assert d["radar"]["radar_1"] == 1.0
        assert d["no_cutoff"]["radar_1"] == 2.0
        assert d["dat_z26"]["radar_1"] == (0.5 if z in (27, 28) else 1.0)
        assert d["dat"]["distance"] == pytest.approx(0.0)


def test_cannot_compare_a_partial_cosrad_archive():
    with pytest.raises(ValueError, match="roster"):
        read_references(json.dumps({"series": []}))


def test_shorter_trajectory_does_not_change_the_reference():
    grid = np.array([0.01, 0.1, 1.0, 100.0])
    orbit = SCENARIOS["K46_01_GEO_P010"].config("peak").orbit
    a = trajectory(orbit, grid, 24, 6, months=1)
    b = trajectory(orbit, grid, 24, 6, months=1, uniform_only=True)
    assert set(b) == {"uniform"}
    np.testing.assert_array_equal(a["uniform"], b["uniform"])


@pytest.mark.parametrize("z", (27, 28))
def test_nek_at_one_mev_per_nucleon_cannot_collapse_after_fe(z):
    # At E=1 and Q=Z, psi(Z) >= psi(Ca), bc(Z) > bc(Ca).
    # Bound Ca's main term from above even with zero modulation.
    ca, ion = IONS[19], IONS[z - 1]
    r = rigidity(ca, 1.0)
    assert rigidity(ion, 1.0) > r
    assert not {20, z}.intersection(AKL)
    beta = np.sqrt(1877.0) / 939.0
    upper = 4 * np.pi * 1e-7 * ca.c * ca.a / ca.z * beta ** (ca.alpha - 1) / r**ca.gamma
    assert unmodulated(ca, 1.0) == pytest.approx(upper, rel=1e-12)
    lower = 0.00023 * np.exp(-0.18 * ca.z)
    bound = np.exp(-0.18 * (z - ca.z)) / (1 + upper / lower)
    assert bound == pytest.approx({27: 0.14686, 28: 0.12267}[z], abs=3e-6)
    e = np.array([1.0])
    calcium = sum(history(ca, e, 2020, 11))
    assert np.all(sum(history(ion, e, 2020, 11)) >= calcium * bound)


def test_mean_cycle_upper_bound_covers_all_applicable_ions():
    for ion in IONS[5:28]:
        h = sum(history(ion, np.array([1.0]), 2020, 22))
        assert 0 < h.max() <= peak_bound(ion)
    assert peak_bound(IONS[25]) == pytest.approx(0.00136790183, rel=1e-7)
    with pytest.raises(ValueError):
        peak_bound(IONS[28])
