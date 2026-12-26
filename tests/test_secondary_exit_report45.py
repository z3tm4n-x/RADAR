"""Step 4.5: distinguish counts on common bins from native histogram shape."""

from copy import deepcopy
from math import fsum, inf, nextafter

import pytest

from radar.shielding import proton_al_secondary as inner
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts import check_secondary_exit_mission45 as check
from scripts.stage4_secondary_batch_operator import Row, exit_grid
from test_secondary_depth_report45 import _job


def test_last_populated_bin_straddles_the_mt3_limit() -> None:
    """The legacy whole-bin support flag can change on a nested grid."""
    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    xs = kernel.nonelastic_cross_section
    assert xs is not None and xs.incident_energy_support is not None
    high = xs.incident_energy_support.maximum_mev
    emitted = max(g[-1] for p in kernel.products for g in p.emitted_energy_mev_by_incident)
    _, edges = exit_grid(True)
    lo, mid, hi = edges[74:77]
    assert lo < emitted < mid < high < hi
    # A proton reaching this bin must be born close enough to the exit
    # that the lower child's entire birth-energy interval is covered.
    reachable = stop.range_at_energy(emitted) - stop.range_at_energy(lo)
    supported = stop.range_at_energy(high) - stop.range_at_energy(mid)
    assert 0.05 < reachable < supported < 1.0
    grids = []
    for split in (False, True):
        centers, grid = exit_grid(split)
        mappings = inner._secondary_exit_mappings(
            output_centers_mev=centers,
            output_edges_mev=grid,
            residual_thickness_g_cm2=0.05,
            stopping_table=stop,
            cross_section_table=xs,
        )
        assert mappings.range_domain_bins == 0
        grids.append(mappings.mappings)
    parent = grids[0][37]
    left, right = grids[1][74:76]
    assert parent.birth_lower_mev == left.birth_lower_mev < emitted
    assert emitted < left.birth_upper_mev == right.birth_lower_mev
    assert parent.birth_upper_mev == right.birth_upper_mev
    assert left.attenuation_supported and not parent.attenuation_supported
    assert not right.attenuation_supported


def _histogram(split: bool, counts: list[float]) -> Row:
    centers, edges = exit_grid(split)
    values = counts + [0.0] * (len(centers) - len(counts))
    return dict(
        edges_mev=edges,
        counts=values,
        integral=fsum(values),
        density_per_mev=[
            v / (b - a) for v, a, b in zip(values, edges[:-1], edges[1:], strict=True)
        ],
    )


def test_common_bin_integral_can_match_while_the_shape_does_not() -> None:
    coarse = _histogram(False, [2.0])
    fine = _histogram(True, [2.0, 0.0])
    assert check._aggregate(fine) == coarse
    a, m, b = fine["edges_mev"][:3]
    assert m - a != b - m
    comparison = check._shape(coarse, fine)
    # Moving all mass into the lower half changes the histogram on BOTH sides.
    assert comparison["histogram_l1_percent"] == pytest.approx(200 * (b - m) / (b - a))
    left, right = comparison["histogram_differences_ge_one_percent"]
    assert left["signed_percent_of_integral"] == pytest.approx(-right["signed_percent_of_integral"])
    assert right["fine_count"] == 0 and right["percent"] is None
    assert right["bin_mev"] == (m, b)


def test_constant_density_is_preserved_and_joint_zero_not_scored() -> None:
    _, edges = exit_grid(True)
    values = [b - a for a, b in zip(edges, edges[1:])]
    fine = _histogram(True, values)
    common = check._aggregate(fine)
    assert common["density_per_mev"] == [1.0] * 81
    assert check._shape(common, fine)["histogram_l1_percent"] == 0.0
    zero = check._shape(_histogram(False, []), _histogram(True, []))
    assert zero["histogram_l1_percent"] is None
    assert not zero["histogram_differences_ge_one_percent"]


@pytest.mark.parametrize(
    "error", ["left", "right", "inside", "negative", "nan", "density", "missing", "sum"]
)
def test_corrupt_fine_histogram_rejected(error: str) -> None:
    fine = _histogram(True, [1.0, 3.0])
    if error in ("left", "inside", "right"):
        edges = list(fine["edges_mev"])
        i = {"left": 0, "inside": 73, "right": -1}[error]
        edges[i] = nextafter(edges[i], inf)
        fine["edges_mev"] = tuple(edges)
    elif error == "negative":
        fine = _histogram(True, [-1.0, 5.0])
    elif error == "nan":
        fine["counts"][7] = float("nan")
    elif error == "density":
        fine["density_per_mev"][0] *= 2.0
    elif error == "missing":
        fine["counts"].pop()
    else:
        fine["integral"] += 1.0
    with pytest.raises(ValueError):
        check._aggregate(fine)


def test_pairing_preserves_units_grid_levels_and_zero_transitions() -> None:
    job = _job()
    for r in job["rows"]:
        r.update(_histogram(False, [r["integral"]]))
    before = deepcopy(job["rows"])
    job["rows"].reverse()
    for r in job["rows"]:
        r.update(_histogram(True, [r["integral"]]))
    job["rows"][0].update(_histogram(True, [11.0, 0.0, 0.0, 1.0]))
    comparisons = check._comparisons(before, job)
    assert len(comparisons) == 12
    first = comparisons[0]
    assert first["axis"] == "exit_bins" and first["mode"] == "cumulative"
    assert first["integral_percent"] == 0 and first["status"] == "PASSED"
    assert first["fine_positive_coarse_zero"] == 1
    assert len(first["failed_bins"]) == 2
    assert first["bin_count_l1_over_fine"] == pytest.approx(2 / 12)
    assert all(c["histogram_l1_percent"] > 0 for c in comparisons)
    job["rows"][0]["unit"] = "cm^-2 s^-1"
    with pytest.raises(ValueError):
        check._comparisons(before, job)
