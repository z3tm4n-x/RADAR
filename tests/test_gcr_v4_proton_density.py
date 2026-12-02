"""Verify the linear batch independently against the production Al call."""

from __future__ import annotations

from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest

from radar.core.types import AssessmentMode
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum
from test_gcr_shielding import _tables
from test_proton_output_grid_primary import _source


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/check_gcr_v4_proton_density.py"
    spec = spec_from_file_location("proton_density_v4_test", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("shield", (0.01, 3.0))
def test_six_source_batch_matches_default_with_real_nonzero_secondary_and_attenuation(
    runner: ModuleType,
    shield: float,
) -> None:
    tables = _tables(survival_sigma_barn=0.4, secondary_sigma_barn=0.6)
    tables = replace(
        tables,
        secondary_proton_kernel=replace(
            tables.secondary_proton_kernel, nonelastic_cross_section=tables.al27_nonelastic_xs
        ),
    )
    # First/last cells cross the table bounds: they must not contribute.
    # Interior cells have different shapes and disjoint support, not just
    # rescaled copies of one input. Both quantity/time conventions are tested.
    grid = (1.0, 10.0, 30.0, 99.0, 300.0)
    batch = {
        (orbit, mode): replace(
            _source(mode),
            x=grid,
            y=(
                9e12,
                float(i),
                float((i + 1) % 3),
                0.0 if mode is AssessmentMode.PEAK else 3e7,
                1e15,
            ),
        )
        for i, orbit in enumerate(("LEO", "GEO", "HEO"))
        for mode in AssessmentMode
    }
    out = runner.responses(batch, tables, shield)
    for k, s in batch.items():
        expected = calculate_gcr_proton_shielding_spectrum(
            spectrum=s, tables=tables, thickness_g_cm2=shield
        )
        assert any(y > 0.0 for y in expected.secondary.y)
        assert out[k] == pytest.approx(expected.secondary.y, rel=3e-13, abs=0)


def test_batch_and_reference_require_same_grid_and_unrounded_nonzero_bins(
    runner: ModuleType,
) -> None:
    a = _source()
    b = replace(a, x=(1.0, 2.0, 3.0, 5.0))
    with pytest.raises(ValueError, match="common"):
        runner.responses(
            {("LEO", AssessmentMode.PEAK): a, ("HEO", AssessmentMode.PEAK): b}, _tables(), 0.1
        )
    runner.compare_bins((1e-100, 0.0), (1e-100, 0.0))
    for mismatched in ((1.02e-100, 0.0), (1e-100, 1e-300), (1e-100,)):
        with pytest.raises(ValueError, match="disagrees"):
            runner.compare_bins((1e-100, 0.0), mismatched)
    assert runner.change(0.0, 0.0) is None
    assert runner.change(1.0, 0.0) is None
    assert runner.change(1.0, 2.0) == 0.5


def test_replay_rejects_moved_interior_knot_even_when_grid_size_and_endpoints_match(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = runner.BASE
    monkeypatch.setattr(runner, "BASE", (grid[0], (grid[0] + grid[1]) / 2, *grid[2:]))
    with pytest.raises(ValueError, match="pinned"):
        runner.sources(1)


def test_real_zero_shield_ladder_retains_all_modes_and_no_secondary(runner: ModuleType) -> None:
    report = runner.run((0.0,), False)
    assert report["normative_export_allowed"] is False
    rows = report["rows"]
    assert len(rows) == 3 * 2 * 3
    assert all(r["primary"] == r["primary_survived"] == r["total"] for r in rows)
    assert all(r["secondary"] == 0.0 for r in rows)
    indexed = {(r["orbit"], r["mode"], r["nodes"]): r for r in rows}
    # Absolute controls from the independently replayed full v4 matrix. Not a
    # physical reference. Do not recover one type by rescaling the other.
    peak = indexed["GEO", "peak", 81]
    fluence = indexed["GEO", "cumulative", 81]
    assert peak["counts_unit"] == "cm^-2 s^-1"
    assert fluence["counts_unit"] == "cm^-2"
    assert peak["total"] == pytest.approx(3.129753907702938, rel=2e-11, abs=0)
    assert fluence["total"] == pytest.approx(329201591.4053216, rel=2e-11, abs=0)
