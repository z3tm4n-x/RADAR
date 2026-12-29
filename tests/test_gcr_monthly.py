"""Compare OST blocks with independent single-month queries (no float tolerance)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from radar.core.project import MissionConfig
from radar.core.types import SolarActivityLevel
from radar.gcr import monthly
from radar.gcr.charge import TimeResolvedGcrProduct
from radar.gcr.model import (
    GcrModelInput,
    OstGcrModel,
    _products_from_source_spectra_time_series,
    ost_gcr_solar_state_for_timeline_energy,
)
from radar.gcr.parameters import GCR_ELEMENT_SYMBOLS, get_ost_akl_parameters, get_ost_gcr_ion_parameters
from radar.solar_activity.cycle import SolarCycleTable
from radar.solar_activity.model import build_mission_solar_activity
from radar.solar_activity.ost import ost_wolf_number_cycle_table


@pytest.mark.parametrize("level", list(SolarActivityLevel))
@pytest.mark.parametrize(
    "year,years,symbols,guards",
    [
        (2030, 2, GCR_ELEMENT_SYMBOLS, False),  # transition from cycle 25 to 26
        (2026, 5, ("H", "He", "Fe", "U"), True),  # annual lag brackets
        (2022, 12, ("H", "O", "Ne"), False),  # reversal, repeated W, opposite parity
    ],
)
def test_month_blocks_match_the_scalar_calendar(
    year: int,
    years: int,
    symbols: tuple[str, ...],
    guards: bool,
    level: SolarActivityLevel,
) -> None:
    mission = MissionConfig(launch_year=year, lifetime_years=years, solar_activity_level=level)
    solar = build_mission_solar_activity(
        mission,
        ost_wolf_number_cycle_table(mission.solar_activity_level),
        reference_start_year=2020,
        reference_cycle_number=25,
    )
    model = OstGcrModel(
        energy_grid_mev_per_nucleon=(1.0, 10.0, 30.0, 100.0, 100_000.0),
        symbols=symbols,
        lag_boundary_grid=guards,
    )
    plan = model._prepare_event_grid(solar)
    expected = tuple(model._source_spectra_for_month(solar, m, plan) for m in range(12 * years))
    with patch.object(
        OstGcrModel, "_source_spectra_for_month", wraps=model._source_spectra_for_month
    ) as single:
        result = model.calculate(GcrModelInput(mission, solar))
    single.assert_called_once_with(solar, 0, plan)
    assert result.launch_spectra == expected[0]
    assert result.products == _products_from_source_spectra_time_series(
        source_spectra_by_month=expected,
        duration_seconds_per_month=solar.month_duration_seconds,
    )
    assert len(result.products) == 6 * len(symbols)
    params = get_ost_gcr_ion_parameters()
    akl = get_ost_akl_parameters()
    for j, first in enumerate(expected[0].ions):
        # A tiny NEK contribution can disappear when added to a large main flux.
        # Compare components directly, not by subtracting rounded totals.
        ions = [month.ions[j] for month in expected]
        args = solar, first.total.x, params[first.symbol]
        for launch in (first, None):
            np.testing.assert_array_equal(monthly._main_rates(*args, launch), [i.main.y for i in ions])
            np.testing.assert_array_equal(monthly._nek_rates(*args, launch), [i.nek.y for i in ions])
        if first.symbol in akl:
            rows, _ = monthly._akl_rates(solar, first, akl[first.symbol])
            assert rows == tuple(i.akl.y for i in ions)
    for product in result.products[::6]:
        assert isinstance(product, TimeResolvedGcrProduct)
        assert len(product.bins) == 12 * years

    if guards:
        # A wrong side is a failure even if the affected month never sets a peak.
        for ion in expected[0].ions:
            ratio = params[ion.symbol].mass_to_charge
            grid = ion.total.x
            np.testing.assert_array_equal(
                monthly.lagged_wolves(solar, grid, ratio),
                [
                    [
                        ost_gcr_solar_state_for_timeline_energy(
                            solar_activity=solar,
                            mission_month_index=m,
                            energy_mev_per_nucleon=e,
                            mass_to_charge=ratio,
                        ).wolf_lagged
                        for e in grid
                    ]
                    for m in range(12 * years)
                ],
            )


def test_nek_pilot_does_not_require_the_launch_wolf_number_to_repeat() -> None:
    months = tuple(SimpleNamespace(wolf_number=w) for w in (30., 50., 50.))
    ion = get_ost_gcr_ion_parameters()["H"]
    y = monthly._nek_rates(SimpleNamespace(months=months), (1., 2.), ion)
    assert y.shape == (3, 2)
    assert (y[0] < y[1]).all()
    np.testing.assert_array_equal(y[1], y[2])


def test_zero_normalization_still_checks_lagged_wolf_after_launch() -> None:
    mission = MissionConfig(launch_year=2026, lifetime_years=5)
    level = mission.solar_activity_level
    wolves = list(ost_wolf_number_cycle_table(level).wolf_numbers)
    wolves[7] = 0.0  # 2027: the invalid delayed value is not visible at launch.
    solar = build_mission_solar_activity(
        mission, SolarCycleTable(level, tuple(wolves), "test", "test"), 2020, reference_cycle_number=25
    )
    model = OstGcrModel(energy_grid_mev_per_nucleon=(10.0, 1000.0), symbols=("Po",))
    assert get_ost_gcr_ion_parameters()["Po"].c == 0.0
    first = model._source_spectra_for_month(solar, 0).ions[0]
    with pytest.raises(ValueError, match="lagged Wolf"):
        monthly._main_rates(solar, first.total.x, get_ost_gcr_ion_parameters()["Po"], first)
