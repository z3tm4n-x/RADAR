"""Portable authenticated-source loader tests; no local production reports needed."""
from __future__ import annotations

from dataclasses import asdict, replace
from enum import Enum
import gzip
from hashlib import sha256
import json
from math import inf, nextafter
from pathlib import Path
from typing import Any, TypedDict

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.core.products import SpectrumProduct
from radar.core.spectra import ModelReference, ParticleSpecies, Spectrum1D, TransformationStep
from radar.core.types import AssessmentMode, RadiationProductKind, SpectrumCompleteness, SpectrumLocation
from radar.gcr.event_grid import EVENT_GRID_POLICY, EVENT_GRID_TRACE_NAME, grid_sha256
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.geomagnetic.ost_penetration import OST_GEOMAGNETIC_PENETRATION_MODEL
from radar.validation.proton_grid_sources import (
    SOURCE_REPORT_SCHEMA, load_proton_grid_sources, spectrum_from_json,
)
from radar.validation.source_grid_matrix import _expected_orbit_parameters, preflight, refine_grid
from test_gcr_pipeline import _typed_mode_gcr_spectrum


class _Budgets(TypedDict, total=False):
    max_compressed_bytes: int
    max_decoded_bytes: int


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=lambda item: item.value if isinstance(item, Enum) else item))


def _fixture() -> tuple[dict[str, Any], dict[AssessmentMode, Spectrum1D]]:
    """Synthetic densities and explicit fake provenance exercise serialization only."""
    plan = preflight(("GEO",), max_level=4, gcr_lag_boundary_grid=True)
    access = _expected_orbit_parameters(plan["orbits"][0], "gcr")
    guards = (1.1, nextafter(1.1, inf))
    levels = []
    baseline = {}
    for level in (1, 2, 4):
        base = refine_grid(BASE, level)
        grid = tuple(sorted(set(base) | set(guards)))
        guard_parameters = {
            "policy": EVENT_GRID_POLICY, "source_timeline_policy": "ost_g1_annual_step_12_months",
            "source_month_count": "60", "literal_source_mass_to_charge": "1.0",
            "solar_timeline_changed": "false", "source_formula_re_evaluation": "every_month_at_every_union_node",
            "annual_crossing_event_count": "1", "annual_crossing_candidate_count": "1",
            "non_adjacent_bracket_count": "0", "max_bracket_relative_width": "2e-16",
            "guard_energies_mev_per_nucleon": json.dumps(guards),
            "base_grid_sha256": grid_sha256(base), "guard_grid_sha256": grid_sha256(guards),
            "base_node_count": str(len(base)), "final_node_count": str(len(grid)),
            "guard_node_count": "2", "inserted_guard_node_count": "2",
        }
        products = []
        for mode in AssessmentMode:
            peak = mode is AssessmentMode.PEAK
            kind = RadiationProductKind.MAXIMUM_FLUX if peak else RadiationProductKind.MISSION_FLUENCE
            spectrum = replace(
                _typed_mode_gcr_spectrum(kind=kind, incomplete=False),
                x=grid, y=tuple(2.0 if peak else 3.0 for _ in grid),
                location=SpectrumLocation.ON_ORBIT, species=ParticleSpecies("H", 1, 1),
                mission_duration_s=None if peak else 157788000.0,
                completeness=SpectrumCompleteness.INCOMPLETE,
                incomplete_reasons=("Synthetic fixture is not physically qualified.",),
                model="synthetic_saved_source",
                model_reference=ModelReference("synthetic_saved_source", "test",
                                               ("OST 134-1044-2007",), ("synthetic",)),
                transformation_chain=(
                    TransformationStep("gcr_source_spectrum", "test", (
                        ("source_tabulated_mass_parameter", "1"), ("component", "total"),
                    )),
                    TransformationStep(EVENT_GRID_TRACE_NAME, "1", tuple(guard_parameters.items())),
                    TransformationStep("mission_products", "3", (
                        ("time_bin_count", "60"), ("aggregation", kind.value),
                    )),
                    TransformationStep("geomagnetic_penetration", MISSION_ACCESS_VERSION, (
                        ("penetration_model", OST_GEOMAGNETIC_PENETRATION_MODEL),
                        ("kp", "3"), ("particle", "proton"), ("time_multiplier", "none"),
                        *((f"operator_{k}", v) for k, v in access.items()),
                        ("source_statistic_application", "source_maximum_not_instantaneous_orbit_maximum"
                         if peak else "mission_fluence_no_time_rescaling"),
                    )),
                ),
            )
            product = SpectrumProduct(kind, spectrum, "Synthetic saved proton")
            products.append({"key": f"gcr:{mode.value}:1", "product": _jsonable(asdict(product))})
            if level == 1:
                baseline[mode] = spectrum
        levels.append({"level": level, "on_orbit_sources": products, "orbit_operators": {"gcr": {
            "kp": 3, "model": OST_GEOMAGNETIC_PENETRATION_MODEL, "model_version": MISSION_ACCESS_VERSION,
            "parameters": [[k, v] for k, v in access.items()],
        }}})
    config = {
        "methodology": {"profile": "ost_134_1044_2007",
                        "solar_activity_monthly_policy": "ost_g1_annual_step_12_months"},
        "mission": {"launch_year": 2026, "lifetime_years": 5, "solar_activity_level": "mean"},
        "kp": 3, "orbit": {"apogee_altitude_km": 35786.0, "perigee_altitude_km": 35786.0,
                            "inclination_deg": 0.0, "argument_of_perigee_deg": 0.0},
    }
    return {
        "schema_version": SOURCE_REPORT_SCHEMA, "gcr_lag_boundary_grid": True,
        "gcr_lag_grid_policy": EVENT_GRID_POLICY, "status": "INCOMPLETE",
        "source_measure": "piecewise_linear_point_density_on_declared_finite_interval",
        "preflight": plan,
        "scenarios": [{"scenario": "GEO", "config": config, "levels": levels}],
        **{flag: False for flag in (
            "normative_export_allowed", "physical_accuracy_verified", "stage4_complete",
            "production_defaults_changed", "proton_transport_convergence_verified",
            "orbit_sampling_convergence_verified",
        )},
    }, baseline


def _write(tmp_path: Path, report: Any) -> tuple[Path, str]:
    payload = gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0)
    path = tmp_path / "saved.json.gz"
    path.write_bytes(payload)
    return path, sha256(payload).hexdigest()


def _raw_source(report: dict[str, Any], level_index: int = 0) -> dict[str, Any]:
    return dict.__getitem__(report["scenarios"][0]["levels"][level_index]["on_orbit_sources"][0]["product"], "spectrum")


def test_six_sources_load_losslessly_without_running_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from radar.gcr.model import OstGcrModel

    monkeypatch.setattr(OstGcrModel, "calculate", lambda *a, **kw: pytest.fail("Source model was rerun."))
    report, baseline = _fixture()
    path, pin = _write(tmp_path, report)
    result = load_proton_grid_sources(path, pin, baseline_sources=baseline)
    assert set(result.sources) == {(level, mode) for level in (1, 2, 4) for mode in AssessmentMode}
    assert result.metadata["baseline_exact"] is True
    assert result.metadata["report_sha256"] == pin
    assert result.metadata["nesting_exact"] is True
    assert result.metadata["normative_export_allowed"] is False
    assert result.metadata["saved_gcr_source_version"] == "test"
    assert result.metadata["installed_gcr_source_version"] == OST_GCR_SOURCE_VERSION
    assert result.metadata["gcr_source_version_matches_installed"] is False
    assert result.metadata["orbit_operator_version"] == MISSION_ACCESS_VERSION
    assert result.metadata["orbit_window_s"] == 157788000.0
    for level_index, level in enumerate((1, 2, 4)):
        for mode_index, mode in enumerate(AssessmentMode):
            raw = report["scenarios"][0]["levels"][level_index]["on_orbit_sources"][mode_index]["product"]["spectrum"]
            assert _jsonable(asdict(result.sources[(level, mode)])) == raw
    with pytest.raises(TypeError):
        result.sources[(1, AssessmentMode.PEAK)] = baseline[AssessmentMode.PEAK]  # type: ignore[index]
    with pytest.raises(TypeError):
        result.metadata["normative_export_allowed"] = True  # type: ignore[index]


def test_archived_source_versions_remain_replayable_but_are_not_current(tmp_path: Path) -> None:
    report, _ = _fixture()
    path, pin = _write(tmp_path, report)
    with pytest.raises(ValueError, match="differs from installed"):
        load_proton_grid_sources(path, pin, require_current_source_version=True)
    # Even six fully nested sources must not mix two normalizations by mode.
    for level in report["scenarios"][0]["levels"]:
        for item in level["on_orbit_sources"]:
            raw = item["product"]["spectrum"]
            if raw["assessment_mode"] == "peak":
                raw["model_reference"]["version"] = OST_GCR_SOURCE_VERSION
                raw["transformation_chain"][0]["version"] = OST_GCR_SOURCE_VERSION
    path, pin = _write(tmp_path, report)
    with pytest.raises(ValueError, match="different GCR source versions"):
        load_proton_grid_sources(path, pin)

    for level in report["scenarios"][0]["levels"]:
        for item in level["on_orbit_sources"]:
            raw = item["product"]["spectrum"]
            raw["model_reference"]["version"] = OST_GCR_SOURCE_VERSION
            raw["transformation_chain"][0]["version"] = OST_GCR_SOURCE_VERSION
    path, pin = _write(tmp_path, report)
    result = load_proton_grid_sources(path, pin, require_current_source_version=True)
    assert result.metadata["gcr_source_version_matches_installed"] is True
    assert result.metadata["normative_export_allowed"] is False
    _raw_source(report)["transformation_chain"][0]["version"] = "inconsistent"
    path, pin = _write(tmp_path, report)
    with pytest.raises(ValueError, match="source trace and model reference"):
        load_proton_grid_sources(path, pin)


@pytest.mark.parametrize("key, value", (
    ("orbit_window_s", "1382400"), ("orbit_window_scope", "finite_window_not_qualified_mission_mean"),
    ("minimum_sampling_days", "16"), ("minimum_orbits", "10"),
    ("orbit_quadrature", "equal_time_left_cells"), ("sample_weight_policy", "equal_samples"),
    ("requested_steps_per_orbit", "60"), ("orbit_sample_count", "963"),
    ("actual_step_s", "1435.7"), ("orbit_last_cell_s", "0"),
    ("orbit_start_time_s", "1"), ("orbit_end_time_s", "1382400"),
    ("orbit_sampling_version", "bounded_orbit_cells_v1"), ("shadow_model", "none"),
    ("averaging", "average_disturbance"), ("local_time_normative_qualified", "true"),
    ("orbit_start_sample_index", "1"), ("orbit_sampling_capped", "true"),
    ("mlt_sample_count", "1"), ("mlt_policy", "explicit_per_sample"),
    ("initial_raan_deg", "90"), ("cutoff_condition", "R>=Rc_star"),
))
def test_pinned_consistent_but_wrong_access_in_all_six_products_is_rejected(
    tmp_path: Path, key: str, value: str,
) -> None:
    report, _ = _fixture()
    for level in report["scenarios"][0]["levels"]:
        operator = level["orbit_operators"]["gcr"]
        operator["parameters"] = list({**dict(operator["parameters"]), key: value}.items())
        for item in level["on_orbit_sources"]:
            orbit = item["product"]["spectrum"]["transformation_chain"][-1]
            params = {**dict(orbit["parameters"]), f"operator_{key}": value}
            orbit["parameters"] = list(params.items())
    path, pin = _write(tmp_path, report)
    with pytest.raises(ValueError, match="full-mission orbit operator"):
        load_proton_grid_sources(path, pin)


@pytest.mark.parametrize("mutation", ("plan", "window", "version", "operator", "missing"))
def test_preflight_and_level_operator_must_agree_with_products(tmp_path: Path, mutation: str) -> None:
    report, _ = _fixture()
    level = report["scenarios"][0]["levels"][-1]
    operator = level["orbit_operators"]["gcr"]
    if mutation == "plan":
        report["preflight"]["orbit_policy"]["min_days"] = 16
    elif mutation == "window":
        report["preflight"]["orbits"][0]["window_s"] = 1382400
    elif mutation == "version":
        operator["model_version"] = "appendix_zh_pointwise_access_v2"
        for item in level["on_orbit_sources"]:
            item["product"]["spectrum"]["transformation_chain"][-1]["version"] = operator["model_version"]
    elif mutation == "operator":
        operator["parameters"].append(["minimum_sampling_days", "16"])
    else:
        del level["orbit_operators"]
    path, pin = _write(tmp_path, report)
    with pytest.raises(ValueError, match="preflight|orbit operator|Malformed"):
        load_proton_grid_sources(path, pin)


@pytest.mark.parametrize("bad", ("", "A" * 64, "0" * 63, "z" * 64, None))
def test_pin_is_required_and_strict(tmp_path: Path, bad: Any) -> None:
    path, _ = _write(tmp_path, _fixture()[0])
    with pytest.raises(ValueError, match="SHA256"):
        load_proton_grid_sources(path, bad)


def test_pin_is_checked_before_gzip_decode(tmp_path: Path) -> None:
    path = tmp_path / "invalid.gz"
    path.write_bytes(b"not gzip")
    with pytest.raises(ValueError, match="SHA256"):
        load_proton_grid_sources(path, "0" * 64)
    with pytest.raises(ValueError, match="gzip"):
        load_proton_grid_sources(path, sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("budget", ({"max_compressed_bytes": 1}, {"max_decoded_bytes": 100},
                                    {"max_decoded_bytes": True}, {"max_decoded_bytes": 1024**3}))
def test_read_budget_is_enforced(tmp_path: Path, budget: _Budgets) -> None:
    path, pin = _write(tmp_path, _fixture()[0])
    with pytest.raises(ValueError, match="budget|limits"):
        load_proton_grid_sources(path, pin, **budget)


@pytest.mark.parametrize("mutation", (
    "missing_mode", "duplicate_mode", "alias_duplicate", "missing_level", "duplicate_level",
    "missing_guard", "guard_hash", "guard_removed", "mixed_endpoint", "common_y_changed",
    "unknown_spectrum_field", "missing_spectrum_field", "bad_units", "bad_mode", "bad_product_kind",
    "wrong_profile", "wrong_mission", "release_flag", "complete", "cleared_reasons",
    "bool_level", "source_time_multiplier", "changed_orbit_trace", "duplicate_geo", "no_geo",
))
def test_malformed_or_changed_provenance_fails_closed(tmp_path: Path, mutation: str) -> None:
    report, _ = _fixture()
    levels = report["scenarios"][0]["levels"]
    source = _raw_source(report)
    if mutation == "missing_mode":
        levels[0]["on_orbit_sources"].pop()
    elif mutation in ("duplicate_mode", "alias_duplicate"):
        duplicate = json.loads(json.dumps(levels[0]["on_orbit_sources"][0]))
        if mutation == "alias_duplicate":
            duplicate["key"] = "unexpected_alias"
        levels[0]["on_orbit_sources"].append(duplicate)
    elif mutation == "missing_level":
        levels.pop()
    elif mutation == "duplicate_level":
        levels[2]["level"] = 2
    elif mutation == "missing_guard":
        source["transformation_chain"].pop(1)
    elif mutation == "guard_hash":
        source["transformation_chain"][1]["parameters"].append(["guard_grid_sha256", "0" * 64])
    elif mutation == "guard_removed":
        index = source["x"].index(1.1)
        source["x"].pop(index)
        source["y"].pop(index)
    elif mutation == "mixed_endpoint":
        _raw_source(report, 1)["x"][-1] += 1.0
    elif mutation == "common_y_changed":
        _raw_source(report, 1)["y"][0] += 1.0
    elif mutation == "unknown_spectrum_field":
        source["invented"] = "field"
    elif mutation == "missing_spectrum_field":
        del source["ordinate_basis"]
    elif mutation == "bad_units":
        source["y_unit"] = "cm^-2 MeV^-1" if source["assessment_mode"] == "peak" else "cm^-2 s^-1 MeV^-1"
    elif mutation == "bad_mode":
        source["assessment_mode"] = "peak" if source["assessment_mode"] == "cumulative" else "cumulative"
    elif mutation == "bad_product_kind":
        levels[0]["on_orbit_sources"][0]["product"]["kind"] = "mean_flux"
    elif mutation == "wrong_profile":
        report["scenarios"][0]["config"]["methodology"]["profile"] = "custom"
    elif mutation == "wrong_mission":
        report["scenarios"][0]["config"]["mission"]["launch_year"] = 2027
    elif mutation == "release_flag":
        report["normative_export_allowed"] = True
    elif mutation == "complete":
        source["completeness"] = "complete"
    elif mutation == "cleared_reasons":
        source["incomplete_reasons"] = []
    elif mutation == "bool_level":
        levels[0]["level"] = True
    elif mutation == "source_time_multiplier":
        source["transformation_chain"][-1]["parameters"] = [
            [key, "1" if key == "time_multiplier" else value]
            for key, value in source["transformation_chain"][-1]["parameters"]
        ]
    elif mutation == "changed_orbit_trace":
        _raw_source(report, 1)["transformation_chain"][-1]["version"] = "changed"
    elif mutation == "duplicate_geo":
        report["scenarios"].append(report["scenarios"][0])
    elif mutation == "no_geo":
        report["scenarios"][0]["scenario"] = "LEO"
    else:
        raise AssertionError(mutation)
    path, pin = _write(tmp_path, report)
    with pytest.raises(ValueError):
        load_proton_grid_sources(path, pin)


def test_optional_baseline_requires_both_modes_and_exact_metadata(tmp_path: Path) -> None:
    report, baseline = _fixture()
    path, pin = _write(tmp_path, report)
    assert load_proton_grid_sources(path, pin).metadata["baseline_exact"] is False
    with pytest.raises(ValueError, match="both"):
        load_proton_grid_sources(path, pin, baseline_sources={AssessmentMode.PEAK: baseline[AssessmentMode.PEAK]})
    baseline[AssessmentMode.PEAK] = replace(baseline[AssessmentMode.PEAK], model="changed")
    with pytest.raises(ValueError, match="baseline"):
        load_proton_grid_sources(path, pin, baseline_sources=baseline)


@pytest.mark.parametrize("raw", (b'{"schema_version":"a","schema_version":"b"}', b'{"x":NaN}'))
def test_duplicate_json_keys_and_nonfinite_constants_are_rejected(tmp_path: Path, raw: bytes) -> None:
    payload = gzip.compress(raw, mtime=0)
    path = tmp_path / "malformed.json.gz"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="Duplicate|Non-finite"):
        load_proton_grid_sources(path, sha256(payload).hexdigest())


@pytest.mark.parametrize("change", ({"x": [True, 2.0]}, {"quantity": None},
                                    {"mission_duration_s": True}, {"model": True}))
def test_deserialization_does_not_accept_boolean_numbers_or_untyped_fields(change: dict[str, Any]) -> None:
    raw = _raw_source(_fixture()[0])
    raw.update(change)
    with pytest.raises(ValueError):
        spectrum_from_json(raw)
