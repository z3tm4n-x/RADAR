"""Step 4.5: verify the outer GL4 rule independently of the costly depth response."""

from functools import partial
from math import fsum, inf, nextafter
from typing import cast

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers
from radar.shielding.proton_al_secondary import SecondaryProtonKernel
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts import check_secondary_gl4_mission45 as gl4
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_batch_operator import Row
from scripts.stage4_secondary_panel_batch import panel_weights

Tables = tuple[ProtonAlRangeEnergyTable, SecondaryProtonKernel]


@pytest.fixture(scope="module")
def tables() -> Tables:
    return load_normative_proton_al_range_table(), load_normative_secondary_proton_kernel()


@pytest.mark.parametrize("subdivisions", [1, 2])
def test_common_panels_preserve_native_linear_moments(tables: Tables, subdivisions: int) -> None:
    # No extra material or reaction knots on this interval at 0.1 g/cm².
    # The second source has its own support and a cusp inside the first source.
    edges = (40.125, 40.25, 40.375, 40.5, 40.625)
    rows: list[Row] = [
        {"x": (edges[0], edges[-1]), "y": (2.0, 5.0)},
        {"x": edges[1:-1], "y": (0.0, 2.0, 0.0)},
    ]
    weights, ledger = panel_weights(rows, 0.1, *tables, subdivisions=subdivisions)
    assert len(weights) == 4 * 4 * subdivisions
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        nodes = [pairs for e, pairs in weights.items() if a < e < b]
        assert len(nodes) == 4 * subdivisions
        expected = {0, 1} if i in (1, 2) else {0}
        assert all({j for j, _ in pairs} == expected for pairs in nodes)

    for i, (a, width) in enumerate(((40.125, 0.5), (40.25, 0.25))):
        terms = [((e - a) / width, w) for e, pairs in weights.items() for j, w in pairs if j == i]
        assert all(0 < u < 1 and w > 0 for u, w in terms)
        # Integral on u=0..1 of u^k times 2+3u or 4 min(u,1-u), respectively.
        # GL4 is exact through degree seven, including the linear source factor.
        for k in range(7):
            moment = (
                2 / (k + 1) + 3 / (k + 2)
                if i == 0
                else 4 * (1 - 2 ** (-k - 1)) / ((k + 1) * (k + 2))
            )
            integral = fsum(w * u**k for u, w in terms)
            assert integral == pytest.approx(width * moment, rel=3e-13, abs=0)
        assert ledger[i]["in_response_domain"] == (1.75, 0.25)[i]
        assert ledger[i]["response_resolution_limited_panels"] == 0
        assert ledger[i]["common_intervals"] == 4
        assert ledger[i]["integration_intervals"] == 4 * subdivisions
        assert ledger[i]["unsplittable_intervals"] == 0


def test_halving_panels_reduces_first_nonexact_moment(tables: Tables) -> None:
    rows: list[Row] = [{"x": (40.125, 40.625), "y": (2.0, 2.0)}]
    coarse, _ = panel_weights(rows, 0.1, *tables)
    fine, _ = panel_weights(rows, 0.1, *tables, subdivisions=2)
    # With u=2(E-40.125), y dE=du. For u^8 the GL4 remainder on [0,1]
    # equals the squared norm of the monic shifted Legendre polynomial P4.
    for n, weights in ((1, coarse), (2, fine)):
        assert len(weights) == 4 * n
        value = fsum(w * (2 * (e - 40.125)) ** 8 for e, pairs in weights.items() for _, w in pairs)
        assert 1 / 9 - value == pytest.approx(1 / (9 * 70**2 * n**8), rel=0, abs=3e-14)


@pytest.mark.parametrize("subdivisions", [1, 2])
def test_adjacent_floats_keep_ramp_weights_after_rounding(
    tables: Tables, subdivisions: int
) -> None:
    a = 125.0
    b = nextafter(a, inf)
    rows: list[Row] = [
        {"x": (a, b), "y": (0.0, 2.0)},
        {"x": (a, b), "y": (2.0, 0.0)},
    ]
    weights, ledger = panel_weights(rows, 0.1, *tables, subdivisions=subdivisions)
    assert set(weights) == {a, b}
    for i, (lo, hi) in enumerate(((a, b), (b, a))):
        # Rounding the abscissa before interpolating y would lose the smaller term.
        low, high = (dict(weights[e])[i] for e in (lo, hi))
        assert 0 < low < high
        assert low + high == pytest.approx(b - a, rel=1e-15, abs=0)
        assert ledger[i]["response_resolution_limited_panels"] == 1
        assert ledger[i]["resolution_limited_incident_integral"] == b - a
        assert ledger[i]["integration_intervals"] == 1
        assert ledger[i]["unsplittable_intervals"] == subdivisions - 1


@pytest.mark.parametrize("subdivisions", [1, 2])
def test_only_active_source_intervals_get_nodes(tables: Tables, subdivisions: int) -> None:
    lower = tables[0].energy_mev[0]
    rows: list[Row] = [
        {"x": (lower / 2, lower), "y": (2.0, 2.0)},
        {"x": (40.0, 41.0), "y": (0.0, 0.0)},
        {"x": (199.99, 200.01), "y": (1.0, 1.0)},
        {"x": (300.0, 301.0), "y": (1.0, 1.0)},
    ]
    weights, ledger = panel_weights(rows, 0.1, *tables, subdivisions=subdivisions)
    assert ledger[0]["outside_panel_range_domain"] == lower
    assert ledger[1]["incident_point_integral"] == 0
    # Incident energy just above the TENDL maximum can slow into support in Al.
    assert ledger[2]["of_which_entrance_above_reaction_max"] == pytest.approx(0.01)
    assert ledger[3]["entire_panel_path_outside_reaction_support"] == 1.0
    assert all(len(pairs) == 1 and pairs[0][0] == 2 for pairs in weights.values())
    assert len(weights) == 8 * subdivisions
    assert sum(199.99 < e < 200.0 for e in weights) == 4 * subdivisions
    assert sum(200.0 < e < 200.01 for e in weights) == 4 * subdivisions
    assert not panel_weights(rows, 0.0, *tables, subdivisions=subdivisions)[0]


def test_refinement_does_not_change_parent_coverage_at_full_depth_cutoff(tables: Tables) -> None:
    # At the mapped upper edge the conservative range bound cannot exclude
    # the parent; applying the bound anew to its right half would exclude it.
    # The GL4 comparison must change only the quadrature, not this ledger.
    stop, kernel = tables
    support = kernel.incident_energy_support
    assert support is not None
    a = stop.energy_at_range(stop.range_at_energy(support.maximum_mev) + 0.1)
    b = a + 1e-4
    rows: list[Row] = [{"x": (a, b), "y": (1.0, 1.0)}]
    for n in (1, 2):
        weights, (book,) = panel_weights(rows, 0.1, *tables, subdivisions=n)
        assert len(weights) == 4 * n
        assert book["in_response_domain"] == b - a
        assert book["of_which_entrance_above_reaction_max"] == b - a
        assert book["entire_panel_path_outside_reaction_support"] == 0


@pytest.mark.parametrize("invalid", [False, True, 0, -1, 3, 1.0, 2.0, "2", None])
def test_subdivision_count_is_strict(tables: Tables, invalid: object) -> None:
    rows: list[Row] = [{"x": (40.125, 40.625), "y": (2.0, 2.0)}]
    with pytest.raises(ValueError):
        panel_weights(rows, 0.1, *tables, subdivisions=cast(int, invalid))


def test_joint_sampler_and_parallel_order_match_independent_serial_runs() -> None:
    # One short real reaction interval; no extrapolation or surrogate response.
    inputs: list[Row] = [
        {"x": (40.125, 40.625), "y": (2.0, 0.25), "mode": "peak"},
        {"x": (40.125, 40.625), "y": (1.0, 3.0), "mode": "cumulative"},
    ]
    combined = batch.job(
        inputs * 2,
        0.1,
        preflight=False,
        builder=gl4._joint,
        sampler=partial(gl4._sample, workers=2),
    )
    assert combined["physical_response_calls"] == 12
    for n in (1, 2):
        separate = batch.job(
            inputs,
            0.1,
            preflight=False,
            builder=partial(panel_weights, subdivisions=n),
        )
        for i, expected in enumerate(separate["rows"]):
            assert expected["integral"] > 0
            actual = combined["rows"][(n - 1) * len(inputs) + i]
            assert actual == dict(expected, distinct_response_grid=4 * n)


def test_no_missing_or_reordered_responses(tables: Tables) -> None:
    row: Row = {"x": (40.125, 40.625), "y": (1.0, 2.0), "mode": "peak"}
    with pytest.raises(ValueError, match="identical incident spectra"):
        gl4._joint([row, dict(row, y=(1.0, 2.1))], 0.1, *tables)
    with pytest.raises(ValueError, match="order"):
        batch.job(
            [row],
            0.1,
            preflight=False,
            builder=panel_weights,
            sampler=lambda _, es: [(es[1], (0.0,) * len(OUT), False)],
        )
    with pytest.raises(ValueError, match="shorter"):
        batch.job([row], 0.1, preflight=False, builder=panel_weights, sampler=lambda *_: [])


def test_isolated_axes_and_strict_threshold() -> None:
    rows = []
    for orbit in ("LEO", "GEO", "HEO"):
        for mode, unit in (("peak", "cm^-2 s^-1"), ("cumulative", "cm^-2")):
            for level in (2, 4):
                for n in (1, 2):
                    count = {(2, 1): 99.0, (2, 2): 99.5, (4, 1): 100.0, (4, 2): 100.0}[level, n]
                    rows.append(
                        dict(
                            orbit=orbit,
                            mode=mode,
                            level=level,
                            subdivisions=n,
                            measure="common_gl4",
                            unit=unit,
                            window_mev=(1.0, 10.0),
                            xy_sha256=str(level),
                            edges_mev=log_bin_edges_from_centers(OUT),
                            integral=count,
                            counts=[count] + [0.0] * (len(OUT) - 1),
                        )
                    )
    checks = gl4._comparisons(rows)
    assert len(checks) == 24
    assert {(c["orbit"], c["mode"], c["axis"], c["fixed"]) for c in checks} == {
        (orbit, mode, axis, fixed)
        for orbit in ("LEO", "GEO", "HEO")
        for mode in ("peak", "cumulative")
        for axis, fixed in (("source", 1), ("source", 2), ("quadrature", 2), ("quadrature", 4))
    }
    for check in checks:
        key = check["axis"], check["fixed"]
        expected = {
            ("source", 1): 1,
            ("source", 2): 0.5,
            ("quadrature", 2): 50 / 99.5,
            ("quadrature", 4): 0,
        }
        assert check["integral_percent"] == pytest.approx(expected[key])
        assert check["status"] == ("FAILED" if key == ("source", 1) else "PASSED")
    with pytest.raises(ValueError, match="duplicated"):
        gl4._comparisons(rows[:-1] + [rows[0]])
    with pytest.raises(ValueError, match="Inconsistent"):
        gl4._comparisons([dict(rows[0], xy_sha256="changed"), *rows[1:]])
