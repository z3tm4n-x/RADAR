from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from radar.core.types import AssessmentMode
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.gcr.penetration import apply_ost_geomagnetic_penetration_to_gcr_products
from radar.shielding.resources import load_normative_shielding_tables
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/check_gcr_v4_orbit_density.py"
    spec = importlib.util.spec_from_file_location("gcr_v4_density", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_changes_use_the_finer_denominator_strict_limit_and_nonzero_reference(runner: ModuleType) -> None:
    a = ("GEO", "peak", 0.01, "Si_LET", "He")
    b = ("GEO", "peak", 0.01, "Si_LET", "Fe")
    rows, summary = runner._comparisons([{a: 101., b: 0.}, {a: 100., b: 0.}, {a: 100., b: 1.}])
    by_ion = {r["component"]: r for r in rows}
    assert by_ion["He"]["states"] == ["exceeds_or_equals_1pct", "below_1pct"]
    assert by_ion["Fe"]["states"] == ["zero_reference", "exceeds_or_equals_1pct"]
    assert by_ion["Fe"]["changes_relative_to_fine"] == [None, 1.]
    assert summary[0]["zero_reference"] == 1
    assert summary[1]["worst"]["component"] == "Fe"
    with pytest.raises(ValueError, match="result rosters"):
        runner._comparisons([{a: 1.}, {a: 1.}, {b: 1.}])
    for bad in (-1., float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Invalid represented"):
            runner._comparisons([{a: 1.}, {a: bad}, {a: 1.}])


def test_roster_does_not_count_mismatched_nickel_or_missing_tables(runner: ModuleType) -> None:
    tables = load_normative_shielding_tables()
    matched, excluded = runner._roster(tables)
    assert len(matched) == 14 and len(excluded) == 77
    assert 28 not in matched and "identities" in excluded["Ni"]
    assert "missing" in excluded["U"]


def test_fixed_support_witness_integrates_interpolant_without_extrapolation(runner: ModuleType) -> None:
    # j(E)=2E-1 on three nonuniform nodes: integral from 2 to 4 = 10.
    assert runner._fixed_interval_integral((1., 3., 6.), (1., 5., 11.), 2., 4.) == 10.
    with pytest.raises(ValueError, match="extrapolate"):
        runner._fixed_interval_integral((1., 3., 6.), (1., 5., 11.), 0.5, 4.)


def test_real_geo_two_modes_zero_and_positive_shield(runner: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    geo = next(s for s in STAGE4_REFERENCE_SCENARIOS if s.name == "GEO")
    config = build_stage4_reference_config(geo, AssessmentMode.CUMULATIVE)
    solar = build_calculation_solar_activity(config)
    src = OstGcrModel(energy_grid_mev_per_nucleon=(1., 10., 100., 1_000., 10_000.),
                      symbols=("H", "He", "Fe"), solar_activity=solar)
    orbital = runner._selected(apply_ost_geomagnetic_penetration_to_gcr_products(
        config=config, products=src.calculate(GcrModelInput(config.mission, solar)).products).products)
    monkeypatch.setattr(runner, "DEPTHS", (0., 0.01))
    stage = runner._level("GEO", orbital, load_normative_shielding_tables(), {2: "He", 26: "Fe"})
    counts = runner._zero_count_by_orbit("GEO", orbital, load_normative_shielding_tables(), {2: "He", 26: "Fe"})
    assert len(counts) == 6
    for mode in ("peak", "cumulative"):
        k = ("GEO", mode, 0., "fixed_Si_energy_support")
        assert counts[*k, "matched_subset_sum"] == pytest.approx(counts[*k, "He"] + counts[*k, "Fe"])
        assert 0 < counts[*k, "Fe"] < stage["GEO", mode, 0., "energy", "Fe"]
    assert len(stage) == 20
    for mode in ("peak", "cumulative"):
        for depth in (0., 0.01):
            key = ("GEO", mode, depth, "Si_LET")
            assert stage[*key, "matched_subset_sum"] == pytest.approx(stage[*key, "He"] + stage[*key, "Fe"])
            assert stage["GEO", mode, depth, "energy", "He"] > 0
    with pytest.raises(ValueError, match="duplicate on-orbit"):
        runner._level("GEO", orbital[:-1], load_normative_shielding_tables(), {2: "He", 26: "Fe"})
