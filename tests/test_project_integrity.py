"""A result is bound to the algorithm, data, exact tables and their receipt."""

from dataclasses import replace
from hashlib import sha256
import json
from unittest.mock import Mock

import pytest

from radar import project_io
from radar.calculation_protocol import calculation_protocol_snapshot
from radar.core.result import CalculationResult, ComponentStatus
from radar.project_file import ProjectFile, project_file_from_dict, project_file_from_json
from radar.spectral_coverage import COVERAGE_TABLE_ID, spectral_coverage_table
from test_spectral_coverage import _result, _spectrum


def _saved():
    # Only one available source: the remaining gaps are honest incomplete entries.
    result = _result(_spectrum(shield=1), shields=(1,))
    result = result.set_output_table(spectral_coverage_table(result))
    result = result.set_component_status(COVERAGE_TABLE_ID, ComponentStatus.INCOMPLETE)
    return ProjectFile.create(result.config, calculation_result=result)


def test_fingerprint_covers_canonical_inputs_and_survives_reformatting():
    project = _saved()
    data = project.to_dict()
    signed_fields = {key: data[key] for key in (
        "algorithm_id", "program_version", "calculation_result", "hze_transport",
    )}
    expected = sha256(json.dumps(
        signed_fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    assert data["result_sha256"] == project.result_sha256 == expected
    restored = project_file_from_json(json.dumps(data, ensure_ascii=True, indent=4))
    assert restored.result_sha256 == expected and not restored.has_legacy_result
    assert restored.to_dict()["result_sha256"] == expected


@pytest.mark.parametrize("damage", ["value", "algorithm", "remove_digest", "remove_table", "remove_coverage"])
def test_altered_current_files_fail_on_read(tmp_path, damage):
    data = _saved().to_dict()
    tables = data["calculation_result"]["output_tables"]
    if damage == "value":
        tables[0]["rows"][0]["value"] = 1e3
    elif damage == "algorithm":
        data["algorithm_id"] = "previous"
    elif damage == "remove_digest":
        del data["result_sha256"]
    elif damage == "remove_table":
        del tables[0]
    else:
        del tables[1]
    path = tmp_path / "altered.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256|алгоритма|result_sha256|покрытию"):
        project_io.read_project_file(path)


def test_inconsistent_output_cannot_get_a_new_digest():
    project = _saved()
    result = project.calculation_result
    spectrum, coverage = result.output_tables
    for tables in (
        (spectrum, spectrum, coverage), (coverage,), (spectrum,),
        (_spectrum(shield=2.0), coverage),
    ):
        with pytest.raises(ValueError, match="идентификатор|покрытию|защита"):
            ProjectFile.create(project.calculation_config, calculation_result=replace(result, output_tables=tables))


@pytest.mark.parametrize("schema", ["1.0", "1.1"])
def test_legacy_replay_is_a_new_result_not_a_relabelled_copy(tmp_path, monkeypatch, schema):
    project = _saved()
    cfg = project.calculation_config
    old = ProjectFile(
        schema, "RADAR", "0.1.0", project.created_at, cfg,
        calculation_protocol_snapshot(cfg, schema_version=schema, program_version="0.1.0"),
    ).to_dict()
    old["calculation_result"] = project.to_dict()["calculation_result"]
    source, target = tmp_path / "old.json", tmp_path / "fresh.json"
    source.write_text(json.dumps(old), encoding="utf-8")
    before = source.read_bytes()
    archive = project_file_from_dict(old)
    assert archive.has_legacy_result and archive.calculation_result is None
    assert archive.result_sha256 is None and archive.algorithm_id is None
    assert archive.archived_result.config == cfg and archive.to_dict() == old
    assert not archive.archived_result._mark_release_validated().is_release_ready()
    with pytest.raises(ValueError, match="пересчитать"):
        project_io.save_project_file(target, cfg, calculation_result=archive.archived_result)
    run = Mock(return_value=CalculationResult(cfg))
    monkeypatch.setattr(project_io, "execute_calculation", run)
    with pytest.raises(ValueError, match="--output"):
        project_io.calculate_project_file(source, output_path=source, replace_existing=True)
    run.assert_not_called()
    fresh = project_io.calculate_project_file(source, output_path=target)
    run.assert_called_once_with(cfg)
    assert fresh.result_sha256 and source.read_bytes() == before
    assert project_io.read_project_file(target) == fresh


@pytest.mark.parametrize(("version", "algorithm"), [
    ("0.2.0", "radar.spectra.100gev.union.ap9-boundary.v1"),
    ("0.2.1", "radar.spectra.100gev.union.proton-let.v2"),
    ("0.2.2", "radar.spectra.100gev.union.exit-10kev.v3"),
    ("0.2.3", "radar.spectra.100gev.union.let-edges.v4"),
    ("0.2.4", "radar.spectra.100gev.union.exit-junction.v5"),
])
def test_archived_results_keep_their_operator_and_require_a_new_file(tmp_path, version, algorithm):
    current = _saved()
    previous = replace(
        current,
        program_version=version,
        calculation_protocol=calculation_protocol_snapshot(
            current.calculation_config, program_version=version,
        ),
    )
    saved = previous.to_dict()
    assert saved["algorithm_id"] == algorithm
    assert current.algorithm_id != previous.algorithm_id
    assert project_file_from_dict(saved).to_dict() == saved
    path = tmp_path / "previous.json"
    path.write_text(previous.to_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="--output"):
        project_io.calculate_project_file(path, output_path=path, replace_existing=True)
    saved["algorithm_id"] = current.algorithm_id
    with pytest.raises(ValueError, match="алгоритма"):
        project_file_from_dict(saved)


def test_exclusive_save_does_not_replace_an_existing_file(tmp_path):
    target = tmp_path / "existing.json"
    target.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        project_io.save_project_file(target, _saved().calculation_config, replace_existing=False)
    assert target.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("item,parts", [(9, (6, 7, 8)), (16, (11, 12))])
@pytest.mark.parametrize("mode", ["peak", "cumulative"])
def test_wrong_spectral_sum_cannot_be_saved_even_if_area_or_digest_matches(item, parts, mode):
    def curve(n, densities):
        table = _spectrum(n, mode=mode, bin_edges="[0, 1, 2]", completeness="incomplete")
        return replace(table, rows=tuple(
            replace(table.rows[0], cells=(i + 0.5, v)) for i, v in enumerate(densities)
        ))

    sources = [curve(n, [1., 2.]) for n in parts]
    scale = float(len(parts))
    result = _result(*sources, curve(item, [scale, scale * 2]), mode=mode)
    result = result.set_output_table(spectral_coverage_table(result))
    project = ProjectFile.create(result.config, calculation_result=result)
    assert project_file_from_dict(project.to_dict()).calculation_result is not None
    with pytest.raises(ValueError, match=f"баланса №{item}"):
        ProjectFile.create(result.config, calculation_result=result.set_output_table(
            curve(item, [scale * 2, scale])
        ))

    data = project.to_dict()
    tables = data["calculation_result"]["output_tables"]
    next(t for t in tables if t["table_id"] == f"fixture_{item}")["rows"][0]["value"] = 0.
    fields = {k: data[k] for k in ("algorithm_id", "program_version", "calculation_result", "hze_transport")}
    data["result_sha256"] = sha256(json.dumps(
        fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    with pytest.raises(ValueError, match=f"баланса №{item}"):
        project_file_from_dict(data)
