"""Verify the linear batch independently against the production Al call."""

from __future__ import annotations

from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import ModuleType

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.core.spectra import ModelReference, Spectrum1D
from radar.core.types import AssessmentMode
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum
from radar.validation.source_grid_matrix import refine_grid
from test_gcr_shielding import _tables
from test_proton_output_grid_primary import _source

ARCHIVE_VERSION = "ost_134_1044_2007_change_2_appendix_v_v6"


def archived_sources(level: int) -> dict[tuple[str, AssessmentMode], Spectrum1D]:
    """Selected sources(level)[orbit, mode].y from git 2528d0f (v4-compatible H).

    Only test inputs, never a fallback for running the historical scripts.
    Keep both LEO grids: 12 shared nodes have different rounded ordinates.
    """
    path = Path(__file__).with_name("fixtures") / "gcr_v4_h_2528d0f.json"
    values = json.loads(path.read_text(encoding="utf-8"))
    grid = refine_grid(BASE, level)
    orbit = "GEO" if level == 1 else "LEO"
    ref = ModelReference("archived_H", ARCHIVE_VERSION, ("OST 134-1044-2007",), (path.name,))
    return {
        (orbit, mode): replace(
            _source(mode), x=grid, y=tuple(values[f"{orbit}_{len(grid)}_{mode.value}"]),
            model=ref.name, model_reference=ref,
            mission_duration_s=None if mode is AssessmentMode.PEAK else 157788000.0,
            incomplete_reasons=("Archived proton test input only.",),
        )
        for mode in AssessmentMode if level == 1 or mode is AssessmentMode.CUMULATIVE
    }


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


def test_archived_replay_rejects_current_source(runner: ModuleType) -> None:
    with pytest.raises(ValueError, match="Archived v4 proton source unavailable.*2528d0f"):
        runner.sources(1)


def test_zero_shield_ladder_retains_all_modes_and_no_secondary(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def analytic(level: int) -> dict[tuple[str, AssessmentMode], Spectrum1D]:
        x = refine_grid(BASE, level)
        return {
            (orbit, mode): replace(_source(mode), x=x, y=tuple(i + slope * e for e in x))
            for i, orbit in enumerate(("LEO", "GEO", "HEO"), 1)
            for mode, slope in ((AssessmentMode.PEAK, 0.01), (AssessmentMode.CUMULATIVE, 1e5))
        }

    monkeypatch.setattr(runner, "sources", analytic)
    report = runner.run((0.0,), False)
    assert report["normative_export_allowed"] is False
    rows = report["rows"]
    assert len(rows) == 3 * 2 * 3
    assert all(r["primary"] == r["primary_survived"] == r["total"] for r in rows)
    assert all(r["secondary"] == 0.0 for r in rows)
    indexed = {(r["orbit"], r["mode"], r["nodes"]): r for r in rows}
    for level in (1, 2, 4):
        for (orbit, mode), source in analytic(level).items():
            row = indexed[orbit, mode.value, len(source.x)]
            assert row["counts_unit"] == ("cm^-2 s^-1" if mode is AssessmentMode.PEAK else "cm^-2")
            exact = (source.x[-1] - source.x[0]) * (source.y[0] + source.y[-1]) / 2
            assert row["total"] == pytest.approx(exact, rel=2e-14, abs=0)


@pytest.mark.parametrize(("mode", "expected"), [
    (AssessmentMode.PEAK, 3.129753907702938),
    (AssessmentMode.CUMULATIVE, 329201591.4053216),
])
def test_archived_geo_zero_shield_controls(
    runner: ModuleType, mode: AssessmentMode, expected: float,
) -> None:
    source = archived_sources(1)["GEO", mode]
    out = calculate_gcr_proton_shielding_spectrum(
        spectrum=source, tables=runner.load_normative_shielding_tables(), thickness_g_cm2=0.0,
    )
    assert out.total.x == source.x and out.total.y == source.y
    assert runner.window_integral(out.total) == pytest.approx(expected, rel=2e-11, abs=0)
