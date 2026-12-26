"""TRARA branch evidence must not act as a mask on the evaluated flux."""

import pytest

from radar.erb import radbelt as rb
from radar.erb.resources import load_ae8_ap8_radbelt_maps


def _sample(
    name: str, il: int, ib: int, thresholds: tuple[float, ...]
) -> tuple[tuple[float, ...], list[int]]:
    """Address the original integer ASC grid; tracing must be numerically inert."""
    model = load_ae8_ap8_radbelt_maps()[name]
    position = {"l_shell": il / model.descriptor[4], "b_over_b0": 1 + ib / model.descriptor[5]}
    trace: list[int] = []
    logs = model.log_integral_flux_gt_e(**position, energies_mev=iter(thresholds), trace=trace)
    assert logs == model.log_integral_flux_gt_e(**position, energies_mev=thresholds)
    assert len(trace) == len(logs) == len(thresholds)
    return logs, trace


@pytest.mark.parametrize(
    ("ib", "flux", "flag"),
    [
        (95, 8.435835199280595, 0),
        (118, 1.6245100496667053, 0),
        (130, 0.0, rb.CONTOUR_END),
        (154, 0.0, rb.CONTOUR_END),
    ],
)
def test_contour_end_follows_interpolated_path(ib, flux, flag):
    # At 0.1 MeV rows 2334 and 2355 end at sum(delta B) = 94 and 154.
    # Neither the minimum nor the maximum predicts the cutoff at IL=2344.
    (log,), trace = _sample("AP8MIN", 2344, ib, (0.1,))
    assert trace == [flag]
    assert (10**log if log > 0 else 0.0) == pytest.approx(flux, rel=1e-12)
    model = load_ae8_ap8_radbelt_maps()["AP8MIN"]
    assert model.integral_flux_gt_e(
        l_shell=2344 / 2048, b_over_b0=1 + ib / 2048, energy_mev=0.1
    ) == pytest.approx(flux, rel=1e-12)


@pytest.mark.parametrize("name", ["AP8MIN", "AP8MAX"])
def test_exact_last_populated_row_and_adjacent_empty_rows(name):
    # At 0.1 MeV both maps end with IL=13516, followed by two empty rows.
    assert _sample(name, 13516, 0, (0.1,)) == ((7063 / 1024,), [0])
    (log,), trace = _sample(name, 13517, 0, (0.1,))
    assert trace == [rb.ONE_SIDED]
    assert log == pytest.approx((7063 / 1024) * (20480 - 13517) / (20480 - 13516))
    assert _sample(name, 20480, 0, (0.1,)) == ((0.0,), [rb.EMPTY_ROWS])


def test_degenerate_first_empty_to_populated_interval():
    assert _sample("AP8MIN", 2299, 0, (0.1,)) == ((0.0,), [rb.ONE_SIDED | rb.DEGENERATE])


@pytest.mark.parametrize("name", ["AP8MIN", "AP8MAX"])
def test_special_energy_can_select_previous_slope_before_reaching_floor(name):
    logs, trace = _sample(name, 13516, 0, (0.8, 1.0, 1.5, 2.0))
    # The 2 MeV layer is empty. Extrapolating the previous slope to 1.5
    # gives a lower log than interpolation between 1 and 2 MeV.
    low, high = 3968 / 1024, 3098 / 1024
    previous_line = high + (high - low) * 0.5 / 0.2
    assert 0 < previous_line < high / 2
    assert logs == pytest.approx((low, high, previous_line, 0.0))
    special = rb.EMPTY_ROWS | rb.SPECIAL_ENERGY
    assert trace == [0, 0, special, special | rb.LOG_FLOOR]


@pytest.mark.parametrize("name", ["AE8MIN", "AE8MAX"])
def test_interior_empty_rows_do_not_mask_interpolated_flux(name):
    # The 4.5 MeV layer has empty rows at IL=3990 and 4200 inside the map.
    logs, trace = _sample(name, 4100, 0, (4.0, 4.25, 4.5))
    assert logs[0] > 0
    assert logs[1:] == (logs[0] / 2, 0.0)
    special = rb.EMPTY_ROWS | rb.SPECIAL_ENERGY
    assert trace == [0, special, special]


@pytest.mark.parametrize("name", ["AE8MIN", "AE8MAX"])
def test_nominal_seven_mev_is_just_outside_encoded_threshold(name):
    logs, trace = _sample(name, 7000, 0, (44799 / 6400, 7.0))
    assert trace == [0, rb.OUTSIDE_ENERGY]
    assert logs[0] > logs[1] > 0


def test_equal_positive_integrals_give_zero_bin_without_map_warnings():
    # Two identical, fully populated layers: the differential really is zero.
    rows = (4, 2048, 2048, 100, 4, 4096, 2048, 100)
    values = (10, 10, *rows, 10, 20, *rows, 0)
    model = rb.RadbeltAscMap(
        name="flat",
        descriptor=(2, 4, 1970, 100, 2048, 2048, 1024, len(values)),
        map_values=values,
        fistep=256.0,
    )
    trace: list[int] = []
    assert model.log_integral_flux_gt_e(
        l_shell=1.5, b_over_b0=1.0, energies_mev=(0.1, 0.2), trace=trace
    ) == (2.0, 2.0)
    assert trace == [0, 0]
    assert model.differential_flux_bins(
        l_shell=1.5, b_over_b0=1.0, lower_energies_mev=(0.1,), log_bin_ratio=2.0
    ) == (0.0,)


@pytest.mark.parametrize("name", ["AP8MIN", "AP8MAX", "AE8MIN", "AE8MAX"])
def test_sparse_repeated_thresholds_match_independent_evaluations(name):
    if name.startswith("AP"):
        il, thresholds = 13516, (0.1, 0.2, 0.2, 0.8, 1.0, 1.5, 2.0, 4.0, 100.0, 300.0)
    else:
        il, thresholds = 4100, (0.05, 0.25, 3.5, 4.0, 4.25, 4.25, 4.5, 5.0, 44799 / 6400, 7.0)
    thresholds += thresholds[::-1]
    logs, trace = _sample(name, il, 0, thresholds)
    for energy, log, flags in zip(thresholds, logs, trace, strict=True):
        assert _sample(name, il, 0, (energy,)) == ((log,), [flags])


def test_lower_threshold_after_high_energy_uses_its_own_bracket():
    logs, trace = _sample("AP8MIN", 2663, 0, (10., .1, 10.))
    assert logs[0] == logs[2]
    assert logs[1] == pytest.approx(4.566520579268293, abs=1.e-13)
    assert trace[1] == 0
