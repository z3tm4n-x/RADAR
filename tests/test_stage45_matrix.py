"""Cross-checks for the diagnostic secondaries matrix; no external programs."""

from __future__ import annotations

from functools import partial
from math import nan, sqrt

import pytest

from radar.shielding import proton_al_secondary as inner
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts.check_stage45_matrix import compare, measure, validate
from scripts.run_stage45_matrix import layout
from scripts.secondary_depth_bisection import _bisected
from scripts.stage4_secondary_batch_operator import Row
from scripts.stage45_native import LIB, Responses


def test_paired_grid_separates_tail_and_cancelling_channels() -> None:
    native = (1.0, 140.0, 180.0)
    edges = layout({"a": native}, 1)
    fine = layout({"a": native}, 2)
    assert edges == (1.0, 140.0, 150.0, 180.0)
    assert fine[::2] == edges
    old = dict(
        source="ap8",
        mode="peak",
        orbit="GEO",
        unit="cm^-2 s^-1",
        level=1,
        incident_unit="cm^-2 s^-1 MeV^-1",
        native_support_mev=(1.0, 180.0),
        ordinate_basis="bin_average",
        xy_sha256="xy",
        counts=[90.0, 10.0, 0.0],
        integral=100.0,
        threshold150=0.0,
    )
    new = dict(old, counts=[50.0, 40.0, 1.0, 7.0, 1.0, 1.0], threshold150=2.0)
    result = compare(old, new, edges, native, "exit", "base", 1.0)
    assert result["total"]["status"] == "PASSED"
    assert result["cut150"]["status"] == "FAILED"
    assert result["native"]["deviations"] == []
    assert result["channel_l1_percent"] == 4.0
    assert len(result["common"]["deviations"]) == 2
    assert result["common"]["deviations"][1]["percent_of_integral"] == 2
    with pytest.raises(ValueError, match="changed"):
        compare(old, dict(new, xy_sha256="other"), edges, native, "exit", "base", 1.0)


def test_zeros_are_not_convergence_or_a_relative_error() -> None:
    assert measure(0, 0)["status"] == "UNSCORED"
    assert measure(0, 1)["status"] == measure(1, 0)["status"] == "FAILED"
    assert measure(1, 0)["percent"] is None
    assert measure(101, 100)["status"] == "FAILED"
    with pytest.raises(ValueError):
        measure(nan, 0)


def test_matrix_support_uses_each_native_interval_only_once() -> None:
    edges = (0.1, 1.0, 150.0, 180.0, 200.0)
    source: Row = dict(
        source="ap8",
        orbit="GEO",
        mode="peak",
        level=1,
        xy_sha256="xy",
        ordinate_basis="bin_average",
        x=(1.0,),
        y=(2.0,),
        edges_mev=(0.1, 1.1),
        version="v",
        provenance={},
        incident_unit="cm^-2 s^-1 MeV^-1",
    )
    out = dict(
        source,
        unit="cm^-2 s^-1",
        counts=[3.0, 5.0, 2.0, 0.0],
        integral=7.0,
        native_support_mev=(0.1, 1.1),
        below_window=3.0,
        above_window=0.0,
        threshold150=2.0,
        incident_point_integral=2.0,
        in_response_domain=1.5,
        outside_panel_range_domain=0.0,
        entire_panel_path_outside_reaction_support=0.5,
    )
    native = (1.0, 180.0)
    validate(out, source, edges, native, 1.0)
    for error in (
        {"threshold150": 1.0},
        {"integral": 10.0},
        {"in_response_domain": 2.0},
        {"level": 4},
    ):
        with pytest.raises(ValueError):
            validate(dict(out, **error), source, edges, native, 1.0)
    with pytest.raises(ValueError):
        validate(out, source, edges, native, 0.0)


@pytest.mark.skipif(not LIB.is_file(), reason="Optional local Step 4.5 numerical cross-check")
@pytest.mark.parametrize(
    ("d", "halves", "energies"),
    [
        (0.01, 1, [0.1, 1.9, 10.0, 27.383, 30.0, 89.51, 198.0, 200.01]),
        (0.1, 2, [7.85, 29.9, 72.05]),
        (1.0, 1, [10.31772575250836, 115.66]),
        (3.0, 1, [52.54, 200.3]),
        (10.0, 2, [100.0, 150.0, 200.0]),
    ],
)
def test_native_matches_scalar_per_channel_and_cache_order(
    d: float, halves: int, energies: list[float]
) -> None:
    s, k = load_normative_proton_al_range_table(), load_normative_secondary_proton_kernel()
    xs = k.nonelastic_cross_section
    assert xs
    edges = (
        0.09576022851972413,
        0.1,
        0.25,
        0.5,
        1.0,
        2.0,
        3.0,
        5.0,
        8.0,
        12.0,
        16.0,
        30.0,
        70.0,
        100.0,
        150.0,
        185.0,
        198.0,
        212.0,
    )
    centers = tuple(sqrt(a * b) for a, b in zip(edges, edges[1:]))
    f = partial(
        inner._single_incident_secondary_response,
        output_centers_mev=centers,
        output_edges_mev=edges,
        thickness_g_cm2=d,
        depth_steps=24,
        survival_integration_steps=64,
        stopping_table=s,
        kernel=k,
        optical_depth_table=inner._build_nonelastic_optical_depth_table(
            stopping_table=s, cross_section_table=xs
        ),
        incident_energy_knots=inner._secondary_incident_energy_knots(kernel=k, stopping_table=s),
        exit_depth_knots_g_cm2=(),
        reuse_birth_survival_partition=True,
    )
    records = Responses().compute(energies + energies[::-1], d, edges, halves, 1)
    for i, e in enumerate(energies):
        ref = f(entrance_energy_mev=e) if halves == 1 else _bisected(f, entrance_energy_mev=e)
        assert records[i].tolist() == records[-i - 1].tolist()
        assert records[i, -1] == ref.attenuation_missing
        assert records[i, :-1].tolist() == pytest.approx(ref.counts, rel=2e-12, abs=0)
