"""Pure, bounded annual-lag event discovery; no orbital/transport calculation."""
from __future__ import annotations

from dataclasses import replace
from math import inf, nextafter, ulp
from typing import Any

import pytest

from radar.core.types import AssessmentMode
from radar.gcr.lag_boundaries import (
    _floating_bracket, augment_energy_grid_with_lag_boundaries, find_ost_lag_boundaries,
)
import radar.gcr.lag_boundaries as boundary_module
from radar.gcr.model import ost_gcr_delay_months_for_timeline_energy
from radar.gcr.parameters import get_ost_gcr_ion_parameters
from radar.solar_activity.cycle import SolarCycleTable
from radar.solar_activity.model import build_calculation_solar_activity, build_mission_solar_activity
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config


def arguments() -> dict[str, Any]:
    config = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.PEAK)
    return {"solar_activity": build_calculation_solar_activity(config),
            "literal_mass_to_charge": get_ost_gcr_ion_parameters()["Fe"].mass_to_charge,
            "energy_bounds_mev_per_nucleon": (20., 35.), "mission_month_indices": (59,)}


def test_real_fe_crossing_has_verified_adjacent_limits_and_exact_endpoint_union() -> None:
    args = arguments()
    result = find_ost_lag_boundaries(**args)
    assert len(result.boundaries) == 1 and not result.normative_export_allowed
    event = result.boundaries[0]
    assert event.mission_month_index == 59 and event.annual_boundary_month_coordinate == 48
    assert (event.left_wolf_number, event.right_wolf_number) == (21.3, 11.7)
    assert (event.left_energy_mev_per_nucleon, event.right_energy_mev_per_nucleon) == (
        28.271775997032396, 28.2717759970324,
    )
    assert event.adjacent_energy_floats and event.local_predicate_monotonic
    assert event.width_mev_per_nucleon > 0 and result.coordinate_evaluations < 150
    for e, side in ((event.left_energy_mev_per_nucleon, False),
                    (event.right_energy_mev_per_nucleon, True)):
        coordinate = 59.5 - ost_gcr_delay_months_for_timeline_energy(
            solar_activity=args["solar_activity"], mission_month_index=59,
            energy_mev_per_nucleon=e, mass_to_charge=args["literal_mass_to_charge"],
        )
        assert (coordinate >= 48) is side
    old = (20., 25., 30., 35.)
    new = augment_energy_grid_with_lag_boundaries(old, result)
    assert len(new) == 6 and all(e in new for e in old)
    assert (new[0], new[-1]) == (old[0], old[-1])
    assert augment_energy_grid_with_lag_boundaries(new, result) == new


@pytest.mark.parametrize("updates", [
    {"literal_mass_to_charge": True}, {"literal_mass_to_charge": 0},
    {"literal_mass_to_charge": 10**400},
    {"energy_bounds_mev_per_nucleon": (20., float("nan"))},
    {"energy_bounds_mev_per_nucleon": (20., inf)},
    {"energy_bounds_mev_per_nucleon": (20., 20.)},
    {"energy_bounds_mev_per_nucleon": (-1., 20.)},
    {"mission_month_indices": ()}, {"mission_month_indices": (59, 59)},
    {"mission_month_indices": (True,)}, {"mission_month_indices": (60,)},
    {"mission_month_indices": ([],)},
    {"max_candidates": 0}, {"max_coordinate_evaluations": True},
])
def test_invalid_inputs_fail_closed(updates: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        find_ost_lag_boundaries(**(arguments() | updates))


def test_exhausted_budgets_return_no_partial_search() -> None:
    with pytest.raises(ValueError, match="evaluation budget"):
        find_ost_lag_boundaries(**(arguments() | {"max_coordinate_evaluations": 1}))
    with pytest.raises(ValueError, match="candidate budget"):
        find_ost_lag_boundaries(**(arguments() | {"mission_month_indices": None, "max_candidates": 1}))


def test_no_event_is_valid_but_empty_selection_is_not_a_pass() -> None:
    result = find_ost_lag_boundaries(**(arguments() | {"energy_bounds_mev_per_nucleon": (100., 100.001)}))
    assert result.boundaries == () and not result.normative_export_allowed
    assert augment_energy_grid_with_lag_boundaries((100., 100.001), result) == (100., 100.001)


def test_identical_annual_wolf_values_do_not_create_a_false_event() -> None:
    args = arguments()
    config = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.PEAK)
    table_values = list(args["solar_activity"].cycle_table_wolf_numbers)
    table_values[10] = table_values[9]
    table = SolarCycleTable(config.mission.solar_activity_level, tuple(table_values), "test", "test")
    args["solar_activity"] = build_mission_solar_activity(config.mission, table, 2020, reference_cycle_number=25)
    result = find_ost_lag_boundaries(**args)
    assert result.annual_crossing_candidates > 0 and result.boundaries == ()


def test_local_float_reversal_keeps_a_real_narrow_bracket_not_a_false_adjacent_root() -> None:
    hole = nextafter(1., inf)
    lo, hi, ordered = _floating_bracket(lambda e: e >= 1. and e != hole, .5, 2.)
    assert lo < 1. < hole < hi and not ordered
    assert hi-lo <= 40*ulp(1.) and nextafter(lo, inf) != hi


# With the printed 938 MeV, the old Fe month-17 crossing is monotone;
# month 31 still exhibits a real floating-point reversal for the same ion.
@pytest.mark.parametrize("symbol,month,energy", [
    ("H", 17, 1549.89188376348),
    ("Fe", 31, 1.681886044396794),
    ("Mn", 17, 469.44537330602),
])
def test_real_full_domain_float_reversals_have_verified_wide_brackets(
    symbol: str, month: int, energy: float,
) -> None:
    args = arguments() | {
        "literal_mass_to_charge": get_ost_gcr_ion_parameters()[symbol].mass_to_charge,
        "energy_bounds_mev_per_nucleon": (1., 79432.82347242821),
        "mission_month_indices": (month,),
    }
    search = find_ost_lag_boundaries(**args)
    event = next(e for e in search.boundaries if e.annual_boundary_month_coordinate == 12)
    assert not event.local_predicate_monotonic and not event.adjacent_energy_floats
    assert event.left_energy_mev_per_nucleon <= energy <= event.right_energy_mev_per_nucleon
    assert 0 < event.width_mev_per_nucleon / energy < 1e-12
    lo, hi = event.left_energy_mev_per_nucleon, event.right_energy_mev_per_nucleon
    for _ in range(8):
        for node, expected in ((lo, False), (hi, True)):
            coordinate = month + 0.5 - ost_gcr_delay_months_for_timeline_energy(
                solar_activity=args["solar_activity"], mission_month_index=month,
                energy_mev_per_nucleon=node, mass_to_charge=args["literal_mass_to_charge"],
            )
            assert (coordinate >= 12) is expected
        lo, hi = nextafter(lo, inf), nextafter(hi, -inf)


def test_float_guard_cap_is_a_failure_not_a_partial_event(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(boundary_module, "MAX_LOCAL_FLOAT_GUARD_STEPS", 8)
    with pytest.raises(ValueError, match="guard budget"):
        find_ost_lag_boundaries(**(arguments() | {
            "energy_bounds_mev_per_nucleon": (1., 79432.82347242821),
            "mission_month_indices": (31,),
        }))


@pytest.mark.parametrize("bounds", [(30., 29.), (28., 28.), (float("nan"), 29.), (19., 29.)])
def test_augmentation_rejects_forged_collapsed_or_outside_brackets(bounds: tuple[float, float]) -> None:
    result = find_ost_lag_boundaries(**arguments())
    event = replace(result.boundaries[0], left_energy_mev_per_nucleon=bounds[0], right_energy_mev_per_nucleon=bounds[1])
    with pytest.raises(ValueError):
        augment_energy_grid_with_lag_boundaries((20., 35.), replace(result, boundaries=(event,)))


def test_augmentation_requires_the_exact_searched_domain() -> None:
    with pytest.raises(ValueError, match="endpoints"):
        augment_energy_grid_with_lag_boundaries((19., 35.), find_ost_lag_boundaries(**arguments()))
