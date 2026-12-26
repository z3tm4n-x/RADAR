"""Step 4.5: simultaneous integration of native AP8 bins and point samples."""

from math import fsum, inf, nan

import pytest

from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts.stage4_secondary_batch_operator import SHIELDS, Row
from scripts.stage4_secondary_panel_batch import panel_weights
from scripts.stage45_weights import weights


def _ap8() -> Row:
    return dict(
        source="ap8",
        ordinate_basis="bin_average",
        edges_mev=(10.0, 12.0, 15.0, 25.0),
        x=(11.0, 13.0, 19.0),
        y=(9.0, 0.0, 1.0),
    )


def _point() -> Row:
    return dict(
        source="sep",
        ordinate_basis="point_sample",
        edges_mev=None,
        x=(13.0, 20.0, 30.0),
        y=(13.0, 20.0, 30.0),
    )


@pytest.mark.parametrize("d", SHIELDS)
@pytest.mark.parametrize("subdivisions", [1, 2])
def test_exact_mixed_moments_and_unchanged_common_panel_count(d: float, subdivisions: int) -> None:
    rows = [_point(), _ap8(), dict(_point(), source="ap9"), dict(_point(), source="gcr")]
    w, books = weights(rows, d, subdivisions)
    assert books[1]["native_support_mev"] == (10, 25)
    assert books[1]["incident_point_integral"] == books[1]["in_response_domain"] == 28
    for key in ("common_intervals", "integration_intervals", "unsplittable_intervals"):
        assert len({b[key] for b in books}) == 1
    if not d:
        assert w == {}
        return
    moments: list[list[float]] = [[] for _ in rows]
    for energy, terms in w.items():
        assert len({index for index, _ in terms}) == len(terms)
        for i, weight in terms:
            if i == 1:
                # The empty AP8 bin must not get a linear ramp from either side.
                assert 10 <= energy <= 12 or 15 <= energy <= 25
            else:
                assert 13 <= energy <= 30
            moments[i].append(weight * energy**2)
    point = (30**4 - 13**4) / 4
    ap8 = (9 * (12**3 - 10**3) + 25**3 - 15**3) / 3
    assert [fsum(m) for m in moments] == pytest.approx([point, ap8, point, point], rel=1e-14)


def test_centres_are_not_breakpoints_and_point_rows_preserve_previous_rule() -> None:
    row = _ap8()
    changed = dict(row, x=(10.25, 14.5, 23.99))
    for n in (1, 2):
        assert weights([row], 1, n) == weights([changed], 1, n)
        assert weights([_point()], 1, n) == panel_weights(
            [_point()],
            1,
            load_normative_proton_al_range_table(),
            load_normative_secondary_proton_kernel(),
            subdivisions=n,
        )


def test_ap8_outside_reaction_support_is_not_erased() -> None:
    row = dict(_ap8(), edges_mev=(195, 205, 400), x=(199, 300), y=(2, 1))
    samples, (book,) = weights([row], 1, 2)
    assert book["incident_point_integral"] == 215
    assert book["entire_panel_path_outside_reaction_support"] > 0
    assert book["of_which_entrance_above_reaction_max"] > 0
    assert max(samples) > 200
    assert book["entire_panel_path_outside_reaction_support"] + book[
        "in_response_domain"
    ] == pytest.approx(215)


@pytest.mark.parametrize(
    "row",
    [
        dict(_ap8(), ordinate_basis="point_sample"),
        dict(_point(), ordinate_basis="bin_average"),
        dict(_point(), edges_mev=(10, 15, 21, 31)),
        dict(_ap8(), edges_mev=None),
        dict(_ap8(), edges_mev=(10, 12, 15)),
        dict(_ap8(), edges_mev=(10, 12, 15, inf)),
        dict(_ap8(), x=(11, 12, 16)),
        dict(_ap8(), y=(1, 2)),
        dict(_ap8(), y=(1, nan, 2)),
    ],
)
def test_invalid_or_mismatched_measures_fail_even_at_zero_shield(row: Row) -> None:
    with pytest.raises(ValueError):
        weights([row], 0, 1)
