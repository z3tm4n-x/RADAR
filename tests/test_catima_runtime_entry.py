"""Explicit CATIMA selection reaches runtime without changing legacy defaults.

Synthetic inventories test dispatch and persistence, not physical accuracy.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

import radar.__main__ as cli
import radar.calculation as calculation
import radar.pipelines.execution as execution
import radar.project_io as project_io
from radar.core.result import NORMATIVE_RELEASE_COMPONENT, ComponentStatus
from radar.shielding.catima_dataset import CatimaHzeDataset
from radar.shielding.hze_policy import CatimaHzeTransportOptions, SrimHzeTransportOptions
from test_srim_runtime_entry import SHA, _config, _options as srim_options, _result


def _options() -> CatimaHzeTransportOptions:
    return CatimaHzeTransportOptions(
        CatimaHzeDataset(SHA, {}, {"fixture": "synthetic-only"}),
        let_edges=(0., 1., 3.),
    )


@pytest.mark.parametrize("provider", ["catima", "srim"])
def test_generic_selection_dispatches_once_to_both_sources_and_not_erb(
    monkeypatch: pytest.MonkeyPatch, provider: str,
) -> None:
    config = _config()
    options = _options() if provider == "catima" else srim_options()
    models = SimpleNamespace(sep_model=object(), gcr_model=object())
    observed: dict[str, dict[str, Any]] = {}
    monkeypatch.setattr(execution, "build_pipeline_source_models", lambda *a, **k: models)

    def pipeline(source: str, **kwargs: Any) -> SimpleNamespace:
        assert source not in observed
        observed[source] = kwargs

        def refuse_release() -> None:
            raise ValueError("synthetic diagnostic provider is INCOMPLETE")

        return SimpleNamespace(
            calculation_result=_result(kwargs["config"], name=f"{source}_{provider}"),
            source_products=(), on_orbit_products=(), shielded_products=(), let_products=(),
            shielding_let_by_thickness=(), production_release_products=refuse_release,
        )

    monkeypatch.setattr(execution, "calculate_sep_pipeline", lambda **kw: pipeline("sep", **kw))
    monkeypatch.setattr(execution, "calculate_gcr_pipeline", lambda **kw: pipeline("gcr", **kw))
    erb = Mock(side_effect=lambda result, config: (result, None))
    monkeypatch.setattr(calculation, "_set_erb_pipeline_source_state", erb)
    monkeypatch.setattr(calculation, "_set_dose_pipeline_state", lambda **kw: kw["result"])
    result = calculation.execute_calculation(config, hze_transport=options)
    assert set(observed) == {"sep", "gcr"}
    for source in observed:
        assert observed[source]["hze_transport"] is options
        assert "srim_hze" not in observed[source]
        assert observed[source][f"{source}_model"] is getattr(models, f"{source}_model")
    erb.assert_called_once()
    assert not erb.call_args.kwargs
    assert result.component_status(NORMATIVE_RELEASE_COMPONENT) is ComponentStatus.INCOMPLETE
    assert not result.is_release_ready()


@pytest.mark.parametrize("entry", ["execute", "sep", "gcr", "project", "save"])
@pytest.mark.parametrize("invalid", ["two_providers", "untyped"])
def test_bad_selection_rejected_before_models_calculation_or_project_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str, invalid: str,
) -> None:
    path = tmp_path / "preserved.radar.json"
    path.write_bytes(b"not to be read or changed")
    sentinel = Mock(side_effect=AssertionError("early selection check required"))
    monkeypatch.setattr(calculation, "_set_solar_activity_state", sentinel)
    monkeypatch.setattr(execution, "build_pipeline_source_models", sentinel)
    monkeypatch.setattr(project_io, "read_project_file", sentinel)
    monkeypatch.setattr(project_io, "execute_calculation", sentinel)
    kwargs: dict[str, Any] = (
        {"srim_hze": srim_options(), "hze_transport": _options()}
        if invalid == "two_providers" else {"hze_transport": object()}
    )
    with pytest.raises(ValueError, match="mutually exclusive|explicit SRIM or CATIMA"):
        if entry == "execute":
            calculation.execute_calculation(_config(), **kwargs)
        elif entry == "sep":
            execution.calculate_sep_pipeline_for_config(_config(), **kwargs)
        elif entry == "gcr":
            execution.calculate_gcr_pipeline_for_config(_config(), **kwargs)
        elif entry == "project":
            project_io.calculate_project_file(path, **kwargs)
        else:
            project_io.calculate_and_save_project_file(path, _config(), **kwargs)
    sentinel.assert_not_called()
    assert path.read_bytes() == b"not to be read or changed"


def test_cli_authenticates_catima_once_and_keeps_paths_out_of_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path, output_path = tmp_path / "input.radar.json", tmp_path / "result.radar.json"
    bundle_path = tmp_path / "machine-local-catima.json"
    source = project_io.save_project_file(input_path, _config())
    original = input_path.read_bytes()
    options = _options()
    load = Mock(return_value=options)
    execute = Mock(side_effect=lambda config, **kwargs: _result(config, name="synthetic_catima"))
    monkeypatch.setattr(CatimaHzeTransportOptions, "from_bundle", load)
    monkeypatch.setattr(project_io, "execute_calculation", execute)
    assert cli.main([
        "run", str(input_path), "--output", str(output_path),
        "--catima-hze-bundle", str(bundle_path), "--catima-hze-sha256", SHA,
    ]) == 0
    load.assert_called_once_with(bundle_path, expected_sha256=SHA)
    execute.assert_called_once_with(source.calculation_config, hze_transport=options)
    saved = project_io.read_project_file(output_path)
    assert saved.calculation_config == source.calculation_config
    assert saved.calculation_result is not None and not saved.calculation_result.is_release_ready()
    serialized = output_path.read_text(encoding="utf-8")
    assert SHA in serialized and bundle_path.name not in serialized
    assert str(tmp_path) not in serialized
    assert input_path.read_bytes() == original


@pytest.mark.parametrize("arguments", [
    ["--catima-hze-bundle", "unused.json"],
    ["--catima-hze-sha256", SHA],
    ["--catima-hze-bundle", "unused.json", "--catima-hze-sha256", SHA,
     "--srim-hze-bundle", "unused.zip", "--srim-hze-sha256", SHA],
])
def test_cli_rejects_missing_pair_and_two_providers_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str],
) -> None:
    path = tmp_path / "preserved.radar.json"
    path.write_bytes(b"preserved")
    sentinel = Mock(side_effect=AssertionError("must not load or calculate"))
    monkeypatch.setattr(cli, "calculate_project_file", sentinel)
    monkeypatch.setattr(SrimHzeTransportOptions, "from_bundle", sentinel)
    monkeypatch.setattr(CatimaHzeTransportOptions, "from_bundle", sentinel)
    assert cli.main(["run", str(path), *arguments]) == 1
    sentinel.assert_not_called()
    assert path.read_bytes() == b"preserved"


def test_cli_authenticated_malformed_json_does_not_read_or_overwrite_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, bundle_path = tmp_path / "preserved.radar.json", tmp_path / "malformed.json"
    path.write_bytes(b"preserved")
    raw = b"authenticated bytes are not JSON"
    bundle_path.write_bytes(raw)
    calculate = Mock(side_effect=AssertionError("must not calculate"))
    monkeypatch.setattr(cli, "calculate_project_file", calculate)
    assert cli.main([
        "run", str(path), "--catima-hze-bundle", str(bundle_path),
        "--catima-hze-sha256", hashlib.sha256(raw).hexdigest(),
    ]) == 1
    calculate.assert_not_called()
    assert path.read_bytes() == b"preserved"
