"""Portable checks of saved-artifact arithmetic; no transport or local data."""

from __future__ import annotations

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import fsum, inf, nextafter
from pathlib import Path
from typing import Any

import pytest


_SPEC = spec_from_file_location(
    "portable_proton_replay_verifier",
    Path(__file__).resolve().parents[1] / "scripts" / "verify_proton_three_orbit_replay.py",
)
assert _SPEC is not None and _SPEC.loader is not None
verifier = module_from_spec(_SPEC)
_SPEC.loader.exec_module(verifier)


def _source(mode: str = "peak") -> dict[str, Any]:
    peak = mode == "peak"
    return {
        "x": [1.0, 2.0],
        "y": [2.0, 6.0],
        "source": "gcr",
        "particle": "proton",
        "location": "on_orbit",
        "shielding": None,
        "assessment_mode": mode,
        "x_unit": "MeV",
        "axis_kind": "kinetic_energy",
        "ordinate_basis": "point_sample",
        "bin_edges": None,
        "angular_basis": "omnidirectional_4pi",
        "y_unit": "cm^-2 s^-1 MeV^-1" if peak else "cm^-2 MeV^-1",
        "quantity": "maximum_differential_flux" if peak else "differential_fluence",
        "temporal_basis": "source_maximum" if peak else "mission_total",
        "mission_duration_s": None if peak else 157788000.0,
        "completeness": "incomplete",
        "incomplete_reasons": ["Physical support remains UNKNOWN."],
    }


def _panel(lower: float, upper: float, kind: str = "evaluate") -> dict[str, Any]:
    return {"lower_mev": lower, "upper_mev": upper, "classification": kind}


def test_independent_fold_of_linear_source_and_constant_response() -> None:
    source = _source()
    before = deepcopy(source)
    cache = {energy: (3.0, 0.0) for energy, _, _ in verifier.panel_samples(1.0, 2.0)}
    result = verifier.fold_source_from_cache(source, [_panel(1.0, 2.0)], cache)
    assert result == pytest.approx((12.0, 0.0), rel=2e-16)
    assert source == before


def test_adjacent_float_panel_uses_normalized_source_not_rounded_energy() -> None:
    lower, upper = 1.0, nextafter(1.0, inf)
    source = {"x": [lower, upper], "y": [1.0, 9.0]}
    samples = verifier.panel_samples(lower, upper)
    cache = {lower: (2.0,), upper: (5.0,)}
    result = verifier.fold_source_from_cache(source, [_panel(lower, upper)], cache)[0]
    expected = fsum(w * ((1.0 - t) * 1.0 + t * 9.0) * cache[e][0] for e, t, w in samples)
    rounded_source = fsum(w * verifier.point_value(source, e) * cache[e][0] for e, _, w in samples)
    assert {e for e, _, _ in samples} == {lower, upper}
    assert result == expected
    assert abs(result - rounded_source) > abs(result) * 0.05


def test_missing_response_is_not_a_zero_contribution() -> None:
    samples = verifier.panel_samples(1.0, 2.0)
    cache = {energy: (1.0,) for energy, _, _ in samples[:-1]}
    with pytest.raises(ValueError, match="Missing response"):
        verifier.fold_source_from_cache(_source(), [_panel(1.0, 2.0)], cache)


@pytest.mark.parametrize("bad", [(-1.0,), (float("nan"),), (True,)])
def test_invalid_response_ordinate_rejected(bad: tuple[float, ...]) -> None:
    cache = {energy: bad for energy, _, _ in verifier.panel_samples(1.0, 2.0)}
    with pytest.raises(ValueError, match="Invalid response"):
        verifier.fold_source_from_cache(_source(), [_panel(1.0, 2.0)], cache)


def test_explicit_unknown_panel_is_not_silently_an_accuracy_pass() -> None:
    source = _source()
    result = verifier.fold_source_from_cache(
        source, [_panel(1.0, 2.0, "omitted_unsupported")], {1.5: (8.0,)}
    )
    assert result == (0.0,)
    assert source["y"] == [2.0, 6.0]  # Positive unrepresented source is not lost.
    comparison = verifier.compare_bin_masses(result, result, 4.0)
    assert comparison["integral"]["zero_status"] == "both_zero"
    assert comparison["integral"]["strictly_below_one_percent"] is None
    assert comparison["l1_strictly_below_one_percent"] is None


def test_unrecognized_panel_classification_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown panel"):
        verifier.fold_source_from_cache(
            _source(), [_panel(1.0, 2.0, "assumed_zero")], {1.5: (1.0,)}
        )


@pytest.mark.parametrize("mode", ["peak", "cumulative"])
def test_valid_time_contracts(mode: str) -> None:
    verifier.check_source_contract(_source(mode), mode)


@pytest.mark.parametrize(
    "field,value",
    [
        ("y_unit", "cm^-2 MeV^-1"),
        ("mission_duration_s", 157788000.0),
        ("temporal_basis", "mission_total"),
        ("quantity", "differential_fluence"),
        ("incomplete_reasons", []),
        ("location", "behind_shield"),
        ("ordinate_basis", "bin_average"),
        ("x", [1.0, True]),
        ("x", [1.0, 1.0]),
        ("y", [2.0, float("inf")]),
        ("y", [True, 2.0]),
    ],
)
def test_source_contract_rejects_units_time_or_invalid_data(field: str, value: Any) -> None:
    source = _source()
    source[field] = value
    with pytest.raises(ValueError):
        verifier.check_source_contract(source, "peak")


def test_cumulative_requires_its_original_mission_duration() -> None:
    source = _source("cumulative")
    source["mission_duration_s"] = None
    with pytest.raises(ValueError, match="contract"):
        verifier.check_source_contract(source, "cumulative")


def test_shape_changes_are_separate_from_same_integral() -> None:
    result = verifier.compare_bin_masses((1.0, 2.0, 0.0), (2.0, 1.0, 0.0), 30.0)
    assert result["integral"]["absolute_relative_to_previous_positive"] == 0.0
    assert result["integral"]["strictly_below_one_percent"] is True
    assert result["l1_relative_to_previous_positive_integral"] == 2.0 / 3.0
    assert result["l1_strictly_below_one_percent"] is False
    assert result["maximum_positive_reference_bin_relative_difference"] == 1.0
    assert result["both_zero_bin_count"] == 1


def test_zero_transitions_are_explicit() -> None:
    result = verifier.compare_bin_masses((0.0, 2.0, 0.0), (1.0, 0.0, 0.0), 4.0)
    assert result["zero_to_positive_bin_count"] == result["positive_to_zero_bin_count"] == 1
    assert result["both_zero_bin_count"] == 1
    upward = verifier.scalar_comparison(0.0, 1.0, 4.0)
    assert upward["zero_status"] == "zero_to_positive"
    assert upward["strictly_below_one_percent"] is None


def test_one_percent_criterion_is_strict() -> None:
    assert verifier.scalar_comparison(100.0, 101.0, 200.0)["strictly_below_one_percent"] is False
    assert verifier.scalar_comparison(100.0, 100.5, 200.0)["strictly_below_one_percent"] is True


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan"), True])
def test_invalid_scalar_comparison_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="Invalid comparison"):
        verifier.scalar_comparison(value, 1.0, 2.0)


@pytest.mark.parametrize("payload", [b'{"a":1,"a":2}', b'{"a":NaN}', b"[]"])
def test_authenticated_json_still_rejects_ambiguous_values(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "input.json"
    path.write_bytes(payload)
    with pytest.raises(ValueError):
        verifier.read_pinned(path, verifier.digest(path))


def test_authentication_rejects_wrong_sha_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        verifier.read_pinned(path, "0" * 64)


def test_historical_pin_paths_are_portable_not_live_file_requirements() -> None:
    assert verifier.canonical_pin_map({"outputs\\historical.py": "a" * 64}) == {
        "outputs/historical.py": "a" * 64
    }


def test_normalized_duplicate_pin_paths_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate normalized"):
        verifier.canonical_pin_map({"outputs\\x.py": "a" * 64, "outputs/x.py": "a" * 64})


@pytest.mark.parametrize("extra", [False, True])
def test_missing_or_foreign_cache_inventory_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: bool
) -> None:
    context: dict[str, Any] = {"test_only": True}
    context_hash = verifier.sha256(verifier.canonical(context)).hexdigest()
    monkeypatch.setattr(verifier, "CONTEXT_SHA", context_hash)
    (tmp_path / "context.json").write_text(json.dumps(context), encoding="utf-8")
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    if extra:
        (folder / "foreign.json").write_text("{}", encoding="utf-8")
    certificate = {
        "verification_passed": True,
        "context_sha256": context_hash,
        "checkpoint_count": 1916,
    }
    with pytest.raises(ValueError, match="Incomplete or foreign cache"):
        verifier.load_cache(tmp_path, certificate)


def _completed_report() -> dict[str, Any]:
    return {
        "orchestration": {
            "complete": True,
            "transport_performed": False,
            "elapsed_whole_job_seconds": 100.0,
            "hard_wall_seconds": 450.0,
        },
        "options": {
            "depth_partition_strategy": "per_output_bin_active_cells",
            "subdivisions": 1,
            "max_response_evaluations": 1916,
            "max_bin_response_evaluations": 155196,
            "max_depth_samples": 52277232,
        },
    }


def test_completed_replay_budget_contract() -> None:
    verifier.check_completed_replay(_completed_report())


@pytest.mark.parametrize(
    "field,value",
    [
        ("complete", False),
        ("transport_performed", True),
        ("elapsed_whole_job_seconds", 450.01),
        ("hard_wall_seconds", 900.0),
    ],
)
def test_partial_or_recomputed_or_overbudget_replay_rejected(field: str, value: Any) -> None:
    report = _completed_report()
    report["orchestration"][field] = value
    with pytest.raises(ValueError):
        verifier.check_completed_replay(report)


def test_changed_replay_algorithm_rejected() -> None:
    report = _completed_report()
    report["options"]["subdivisions"] = 2
    with pytest.raises(ValueError, match="algorithm"):
        verifier.check_completed_replay(report)
