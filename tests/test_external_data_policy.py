"""Publication gating never converts bad evidence or synthetic tests into skips."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any, cast

import pytest

import conftest as policy


@pytest.mark.parametrize("module,function,fixtures", [
    ("test_nist_astar.py", "test_row_rejects_invalid_numbers", set()),
    ("test_nist_astar.py", "test_no_filesystem_extraction_or_unsafe_archive_members", set()),
    ("test_nist_astar_live.py", "test_printing_half_unit_is_derived_from_token_precision", set()),
    ("test_astar_helium_controls.py", "test_exact_total_to_per_mass_mapping_no_stopping_multiplier", {"generator"}),
    ("test_astar_helium_comparison.py", "test_reference_total_and_csda_not_projected", {"runner"}),
    ("test_catima_candidate_generator.py", "test_changed_source_is_rejected", {"generator"}),
    ("test_iaea_stopping_controls.py", "test_missing_selected_record_inventory_rejected", {"generator"}),
    ("test_iaea_stopping_comparison.py", "test_run_report_keeps_sources_separate_and_all_gates_closed", {"case"}),
    ("test_nymmik_source_validation.py", "test_source_reference_does_not_silently_apply_radar_floor", {"runner"}),
    ("test_srim_source_catalog.py", "test_noncontrol_values_rejected_before_formatting", set()),
    ("test_srim_source_extension.py", "test_noncontrol_cannot_format_native_input", set()),
    ("test_gsi_atima_anchors.py", "test_collect", {"native_report"}),
])
def test_synthetic_items_stay_enabled(module: str, function: str, fixtures: set[str]) -> None:
    assert policy.required_artifacts(module, function, fixtures) == ()


@pytest.mark.parametrize("module,fixture,expected", [
    ("test_nist_astar.py", "members", policy.ARCHIVE),
    ("test_nymmik_source_validation.py", "source_text", policy.NYMMIK + "cornymmik"),
    ("test_nymmik_source_validation.py", "report", policy.NYMMIK_LIBRARY + "atInvVect.c"),
    ("test_iaea_stopping_reference.py", "actual_report", policy.IAEA + "data.zip"),
    ("test_nist_astar_live.py", "aluminum_html", policy.STAR + "live_astar_013.html"),
    ("test_astar_helium_controls.py", "control_context", policy.HEADER),
    ("test_astar_helium_comparison.py", "comparison_context", policy.STAR + "download.html"),
    ("test_srim_source_catalog.py", "copied", policy.MANIFEST),
    ("test_srim_source_extension.py", "baseline", policy.MANIFEST),
    ("test_srim_source_campaign.py", "catalog", policy.MANIFEST),
    ("test_srim_extension_campaign.py", "catalog", policy.MANIFEST),
    ("test_srim_source_summary.py", "controls", policy.MANIFEST),
    ("test_srim_upper_full_comparison.py", "roster", policy.MANIFEST),
])
def test_fixture_closure_marks_only_actual_dependency(module: str, fixture: str, expected: str) -> None:
    assert expected in policy.required_artifacts(module, "test_any", {fixture})
    assert policy.required_artifacts("unrelated.py", "test_any", {fixture}) == ()


@pytest.mark.parametrize("material", [13, 14])
def test_direct_parameterized_html_uses_only_selected_material(material: int) -> None:
    paths = policy.required_artifacts(
        "test_nist_astar_live.py",
        "test_retained_official_responses_preserve_whole_particle_axis_and_tokens", set(),
        {"material": material})
    assert paths == (policy.STAR + f"live_astar_{material:03d}.html",)
    paths = policy.required_artifacts(
        "test_astar_helium_comparison.py",
        "test_live_and_archive_are_separate_and_missing_22_5_is_explicit", set(),
        {"material_id": material})
    assert set(paths) == {policy.ARCHIVE, policy.STAR + f"live_astar_{material:03d}.html"}


def test_existing_corrupt_bytes_are_not_a_reason_to_skip(tmp_path: Path) -> None:
    path = tmp_path / "archive.zip"
    assert policy.missing_artifacts(("archive.zip",), tmp_path) == ("archive.zip",)
    path.write_bytes(b"wrong bytes -- original integrity test must fail")
    assert policy.missing_artifacts(("archive.zip",), tmp_path) == ()
    assert path.read_bytes() == b"wrong bytes -- original integrity test must fail"


def test_srim_snapshot_is_offline_and_requires_both_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(policy, "ROOT", tmp_path)
    name = "source.py"
    expected = sha256(b"original").hexdigest()
    reviewed = {name: sha256(b"reviewed").hexdigest()}
    calls = []

    def git(args: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append(args)
        assert kwargs["cwd"] == tmp_path
        return SimpleNamespace(returncode=0, stdout=b"wrong blob")

    monkeypatch.setattr(subprocess, "run", git)
    path = tmp_path / name
    path.write_bytes(b"original")
    assert policy._srim_source_bytes(name, expected, reviewed) == b"original"
    path.write_bytes(b"unreviewed")
    with pytest.raises(ValueError, match="Unreviewed"):
        policy._srim_source_bytes(name, expected, reviewed)
    assert not calls
    path.write_bytes(b"reviewed")
    with pytest.raises(ValueError, match="invalid local SRIM source"):
        policy._srim_source_bytes(name, expected, reviewed)
    assert calls == [["git", "--no-lazy-fetch", "cat-file", "blob",
                      f"{policy.SRIM_REVISION}:{name}"]]
    assert path.read_bytes() == b"reviewed"


def _item(module: str, function: str, fixtures: tuple[str, ...] = (), *,
          require: bool = False) -> tuple[pytest.Item, list[Any]]:
    marks: list[Any] = []
    value = SimpleNamespace(path=Path(module), originalname=function,
                            name=function + "[parameter]", fixturenames=fixtures,
                            config=SimpleNamespace(getoption=lambda option: require),
                            add_marker=marks.append)
    return cast(pytest.Item, value), marks


def test_collection_marker_does_not_skip_whole_module() -> None:
    external, marked = _item("test_nist_astar.py", "test_invalid_lookup")
    synthetic, untouched = _item("test_nist_astar.py", "test_row_rejects_invalid_numbers")
    policy.pytest_collection_modifyitems([external, synthetic])
    assert [mark.name for mark in marked] == ["external_data"]
    assert untouched == []


def test_missing_skip_names_exact_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    item, _ = _item("test_nist_astar.py", "test_invalid_lookup")
    monkeypatch.setattr(policy, "missing_artifacts", lambda paths: paths)
    with pytest.raises(pytest.skip.Exception, match="research/nist_star_20261031/STAR.tar.gz"):
        policy.pytest_runtest_setup(item)


def test_present_artifact_setup_does_not_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    item, _ = _item("test_nist_astar.py", "test_invalid_lookup")
    monkeypatch.setattr(policy, "missing_artifacts", lambda paths: ())
    policy.pytest_runtest_setup(item)


def test_strict_external_mode_fails_instead_of_skipping(monkeypatch: pytest.MonkeyPatch) -> None:
    item, _ = _item("test_iaea_stopping_reference.py", "test_actual_selection_coverage",
                    ("actual_report",), require=True)
    monkeypatch.setattr(policy, "missing_artifacts", lambda paths: paths)
    with pytest.raises(pytest.fail.Exception, match="references.zip"):
        policy.pytest_runtest_setup(item)


def test_fixture_requirements_are_deduplicated() -> None:
    actual = policy.required_artifacts("test_srim_source_extension.py", "test_any",
                                       {"catalog", "baseline", "copied"})
    assert actual == (policy.MANIFEST,)


def test_iaea_fake_backend_retains_unmocked_header_dependency() -> None:
    assert policy.required_artifacts(
        "test_iaea_stopping_controls.py",
        "test_generator_records_full_selection_and_all_qualification_boundaries",
        {"control_context", "generator"}) == (policy.HEADER,)
    assert policy.required_artifacts(
        "test_iaea_stopping_controls.py",
        "test_source_and_bytecode_verification_failure_precedes_native_load",
        {"control_context", "generator"}) == ()


def test_radef_identity_checks_require_existing_document_before_hash_mock() -> None:
    assert policy.required_artifacts(
        "test_iaea_stopping_controls.py", "test_radef_document_identity_is_verified",
        {"generator"}) == (policy.RADEF,)


def test_bad_archive_negatives_still_read_upstream_pins_first() -> None:
    assert policy.required_artifacts(
        "test_astar_helium_controls.py", "test_bad_archive_rejected_before_native_load",
        {"generator"}) == (policy.HEADER,)
    assert set(policy.required_artifacts(
        "test_iaea_stopping_controls.py", "test_bad_archives_fail_before_native_loading",
        {"generator"})) == {policy.HEADER, policy.RADEF}
