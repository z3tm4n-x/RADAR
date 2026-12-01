"""Offline seven-point original-GSI charge comparison; no native/network calls."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, localcontext
import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from test_gsi_atima_anchors import evidence, response


@pytest.fixture(scope="module")
def worker() -> ModuleType:
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return importlib.import_module("gsi_si_charge_comparison")


@pytest.fixture
def campaign(worker: ModuleType, monkeypatch: pytest.MonkeyPatch,
             tmp_path: Path) -> dict[str, Any]:
    """Synthetic material/charge responses, never a physics acceptance fixture."""
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    (tmp_path / "outputs").mkdir()
    (tmp_path / "scripts").mkdir()
    verifier = tmp_path / "scripts/probe_si_charge_controls.py"
    verifier.write_text("# synthetic verifier, never executed\n", encoding="utf-8")
    pins = {"synthetic_collector": "a" * 64}
    production = {"synthetic_production": "b" * 64}
    monkeypatch.setattr(worker, "code_pins", lambda: dict(pins))
    monkeypatch.setattr(worker.native, "production_hashes", lambda: dict(production))
    requests = worker.plan()["requests"]
    by_url = {worker.gsi.request_url(row): row for row in requests}
    calls: list[str] = []

    def fake_fetch(url: str) -> dict[str, Any]:
        calls.append(url)
        if url in worker.gsi.SOURCE_URLS:
            text = 'V1.41 <form action="atima14_script.cgi">'
        else:
            text = response(by_url[url], "20.000000").replace(
                "92.000000 - 92.000000", "91.500000 - 91.499000")
        return evidence(worker.gsi, url, text)

    monkeypatch.setattr(worker.gsi, "fetch", fake_fetch)
    rows = []
    for request in requests:
        rows.append({"energy_mev_per_source_a": request["energy_mev_per_nucleon"],
                     "variants": {
                         "pierce_blann": {"effective_charge": 91.25,
                                          "electronic_mev_cm2_g": 19000.,
                                          "nonradiative_mev_cm2_g": 19100.,
                                          "total_mev_cm2_g": 19200.},
                         "bare": {"effective_charge": 92.,
                                  "electronic_mev_cm2_g": 20100.,
                                  "nonradiative_mev_cm2_g": 20200.,
                                  "total_mev_cm2_g": 20300.}}})
    native_path = tmp_path / "native.json"
    native_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    native_sha = worker.native.sha256(native_path)
    monkeypatch.setattr(worker, "read_native", worker.io.read_pinned)
    return {"calls": calls, "cache": tmp_path / "outputs/cache", "pins": pins,
            "production": production, "native": native_path, "native_sha": native_sha,
            "rows": rows, "verifier": verifier}


def retain(worker: ModuleType, path: Path, payload: dict[str, Any]) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(worker.native.sha256(path))


def compare(worker: ModuleType, campaign: dict[str, Any], tmp_path: Path,
            raw: dict[str, Any]) -> dict[str, Any]:
    path = tmp_path / "raw.json"
    result: dict[str, Any] = worker.compare(path, retain(worker, path, raw),
                                         campaign["native"], campaign["native_sha"])
    return result


def test_plan_has_exact_seven_uranium_silicon_requests_and_eleven_urls(worker: ModuleType) -> None:
    plan = worker.plan()
    assert len(plan["requests"]) == 7
    assert len(plan["urls"]) == len(set(plan["urls"])) == 11
    assert plan["urls"][:4] == list(worker.gsi.SOURCE_URLS)
    for request, energy, url in zip(plan["requests"], range(400, 1001, 100),
                                    plan["urls"][4:], strict=True):
        assert request == {"z": 92, "mass_parameter_u_decimal": "238", "material_z": 14,
                           "energy_mev_per_nucleon": float(energy)}
        assert urlsplit(url).scheme == "https"
        assert urlsplit(url).netloc == "web-docs.gsi.de"
        assert urlsplit(url).path.endswith("/atima14_script.cgi")
        assert parse_qs(urlsplit(url).query) == {
            "zp": ["92"], "massp": ["238"], "energy": [f"{energy}.0"],
            "Zt": ["14"], "at": ["0"], "thickness": ["1"]}


def test_plan_returns_fresh_structures(worker: ModuleType) -> None:
    changed = worker.plan()
    changed["requests"][0]["z"] = 1
    changed["urls"].clear()
    assert worker.plan()["requests"][0]["z"] == 92
    assert len(worker.plan()["urls"]) == 11


def test_collection_and_immutable_cache_replay(worker: ModuleType, campaign: dict[str, Any]) -> None:
    first = worker.collect(campaign["cache"])
    second = worker.collect(campaign["cache"])
    assert first == second
    assert campaign["calls"] == worker.plan()["urls"]
    assert len(first["source_evidence"]) == 4
    assert len(first["responses"]) == 7
    assert first["code_sha256"] == campaign["pins"]
    assert first["production_sha256"] == campaign["production"]
    assert all(type(first[k]) is type(v) and first[k] == v for k, v in worker.FLAGS.items())
    assert len(worker.validate_raw(first)) == 7


def test_cache_outside_outputs_rejected_before_fetch(worker: ModuleType,
    campaign: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outputs"):
        worker.collect(tmp_path / "outside")
    assert not campaign["calls"]


def test_cache_corruption_does_not_refetch(worker: ModuleType, campaign: dict[str, Any]) -> None:
    worker.collect(campaign["cache"])
    first_url = worker.plan()["urls"][0]
    cache_file = campaign["cache"] / (worker.gsi.digest(first_url.encode("ascii")) + ".json")
    record = json.loads(cache_file.read_text(encoding="utf-8"))
    record["text"] = "tampered"
    retain(worker, cache_file, record)
    with pytest.raises(ValueError):
        worker.collect(campaign["cache"])
    assert len(campaign["calls"]) == 11


def test_component_ratios_and_charge_difference_keep_distinct_meanings(worker: ModuleType,
    campaign: dict[str, Any], tmp_path: Path) -> None:
    result = compare(worker, campaign, tmp_path, worker.collect(campaign["cache"]))
    assert len(result["rows"]) == 7
    assert all(type(result[k]) is type(v) and result[k] == v for k, v in worker.FLAGS.items())
    first = result["rows"][0]
    assert first["gsi"]["generic_stopping_operator_not_identified_as_electronic_let"] is True
    assert first["gsi"]["response_model_label"] == "Atima 1.4"
    assert first["gsi"]["stopping_mev_cm2_g_decimal"] == "20000.000000"
    assert first["gsi_half_print_unit_mev_cm2_g"] == 0.0005
    assert first["charge_in_native_minus_gsi"] == {"pierce_blann": -.25, "bare": .5}
    for variant, values in campaign["rows"][0]["variants"].items():
        for component in ("electronic", "nonradiative", "total"):
            observed = first["native_vs_generic_gsi"][variant][component]
            value = Decimal(str(values[f"{component}_mev_cm2_g"]))
            with localcontext() as ctx:
                ctx.prec = 60
                expected = 100 * (value / Decimal("20000") - 1)
                low = 100 * (value / Decimal("20000.0005") - 1)
                high = 100 * (value / Decimal("19999.9995") - 1)
            assert observed["percent_of_gsi"] == pytest.approx(float(expected), abs=3e-14)
            assert observed["gsi_print_rounding_interval_percent"] == pytest.approx(
                [float(low), float(high)], abs=3e-14)
    assert result["native_report_sha256"] == campaign["native_sha"]
    assert result["native_verifier_sha256"] == worker.native.sha256(campaign["verifier"])
    assert any("GLOBAL-off" in line for line in result["limitations"])
    assert any("not fitted charge or uncertainty bounds" in line for line in result["limitations"])


@pytest.mark.parametrize("field,value", [
    ("status", "COMPLETE"), ("normative_export_allowed", True), ("release_ready", True),
    ("production_replacement_allowed", True), ("electronic_let_equivalence_verified", True),
    ("experimental_validation", True), ("production_defaults_changed", True),
    ("charge_model_selected", True), ("bare_charge_is_uncertainty_bound", True),
    ("normative_export_allowed", 0), ("release_ready", None),
    ("schema_version", "other"), ("code_sha256", {}), ("production_sha256", {}),
])
def test_raw_policy_and_pin_changes_fail_closed(worker: ModuleType, campaign: dict[str, Any],
    field: str, value: Any) -> None:
    raw = worker.collect(campaign["cache"])
    raw[field] = value
    with pytest.raises(ValueError):
        worker.validate_raw(raw)


@pytest.mark.parametrize("field", ["source_evidence", "responses"])
@pytest.mark.parametrize("change", ["missing", "extra", "reorder", "duplicate"])
def test_raw_exact_order_and_count(worker: ModuleType, campaign: dict[str, Any],
    field: str, change: str) -> None:
    raw = worker.collect(campaign["cache"])
    rows = raw[field]
    if change == "missing":
        rows.pop()
    elif change == "extra":
        rows.append(deepcopy(rows[0]))
    elif change == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[1] = deepcopy(rows[0])
    with pytest.raises(ValueError):
        worker.validate_raw(raw)


@pytest.mark.parametrize("field,value", [
    ("url", "https://example.com"), ("sha256", "0" * 64), ("text", "changed"),
    ("raw_base64", "invalid"), ("http_status", 201),
    ("retrieved_utc", "2026-12-01T12:00:00"), ("text_encoding", "utf-16"),
])
def test_response_byte_evidence_checked(worker: ModuleType, campaign: dict[str, Any],
    field: str, value: Any) -> None:
    raw = worker.collect(campaign["cache"])
    raw["responses"][0][field] = value
    with pytest.raises(ValueError):
        worker.validate_raw(raw)


@pytest.mark.parametrize("text", ["V1.41", '<form action="atima14_script.cgi">',
                                   'V1.41 <form action="other.cgi">'])
def test_source_form_version_and_original_route_required(worker: ModuleType,
    campaign: dict[str, Any], text: str) -> None:
    raw = worker.collect(campaign["cache"])
    raw["source_evidence"][1] = evidence(worker.gsi, worker.gsi.SOURCE_URLS[1], text)
    with pytest.raises(ValueError, match="route"):
        worker.validate_raw(raw)


@pytest.mark.parametrize("key,value", [("z", 91), ("mass_parameter_u_decimal", "239"),
    ("material_z", 13), ("energy_mev_per_nucleon", 401.)])
def test_altered_physics_plan_rejected(worker: ModuleType, campaign: dict[str, Any],
    key: str, value: Any) -> None:
    raw = worker.collect(campaign["cache"])
    raw["plan"]["requests"][0][key] = value
    with pytest.raises(ValueError):
        worker.validate_raw(raw)


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_energy", "extra_variant"])
def test_native_exact_matching_rows_required(worker: ModuleType, campaign: dict[str, Any],
    tmp_path: Path, change: str) -> None:
    raw = worker.collect(campaign["cache"])
    rows = campaign["rows"]
    if change == "missing":
        rows.pop(0)
    elif change == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif change == "wrong_energy":
        rows[0]["energy_mev_per_source_a"] = 401.
    else:
        rows[0]["variants"]["atima14"] = deepcopy(rows[0]["variants"]["bare"])
    campaign["native_sha"] = retain(worker, campaign["native"], {"rows": rows})
    with pytest.raises(ValueError):
        compare(worker, campaign, tmp_path, raw)


@pytest.mark.parametrize("target", ["code", "production"])
def test_collection_rejects_changes_during_acquisition(worker: ModuleType,
    campaign: dict[str, Any], monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    fetch = worker.gsi.fetch

    def changed_fetch(url: str) -> dict[str, Any]:
        result: dict[str, Any] = fetch(url)
        campaign["pins" if target == "code" else "production"]["new"] = "c" * 64
        return result

    monkeypatch.setattr(worker.gsi, "fetch", changed_fetch)
    with pytest.raises(ValueError):
        worker.collect(campaign["cache"])


@pytest.mark.parametrize("target", ["raw", "native", "code", "production", "verifier"])
def test_comparison_rejects_changes_during_native_read(worker: ModuleType,
    campaign: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    raw = worker.collect(campaign["cache"])
    raw_path = tmp_path / "raw.json"
    raw_sha = retain(worker, raw_path, raw)
    read_native = worker.read_native

    def changed_read(path: Path, sha: str) -> dict[str, Any]:
        result: dict[str, Any] = read_native(path, sha)
        if target == "raw":
            raw_path.write_text("changed", encoding="utf-8")
        elif target == "native":
            path.write_text("changed", encoding="utf-8")
        elif target == "verifier":
            campaign["verifier"].write_text("# changed\n", encoding="utf-8")
        else:
            campaign["pins" if target == "code" else "production"]["new"] = "c" * 64
        return result

    monkeypatch.setattr(worker, "read_native", changed_read)
    with pytest.raises(ValueError):
        worker.compare(raw_path, raw_sha, campaign["native"], campaign["native_sha"])


@pytest.mark.parametrize("old,new", [("Mass_p=238", "Mass_p=239"),
    ("A=238.000000", "A=239.000000"), ("Zt=14 At=0", "Zt=13 At=0"),
    ("pot=173.000000", "pot=166.000000"),
    ("20.000000 MeV", "0.020000 MeV"), ("20.000000 MeV", "4760.000000 MeV")])
def test_raw_replays_shared_parser_input_and_unit_guards(worker: ModuleType,
    campaign: dict[str, Any], old: str, new: str) -> None:
    raw = worker.collect(campaign["cache"])
    record = raw["responses"][0]
    assert old in record["text"]
    raw["responses"][0] = evidence(worker.gsi, record["url"], record["text"].replace(old, new))
    with pytest.raises(ValueError):
        worker.validate_raw(raw)


def test_cli_refuses_overwrite_before_acquisition(worker: ModuleType, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "keep.json"
    output.write_text("keep", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["test", "--mode", "collect", "--output", str(output)])
    monkeypatch.setattr(worker, "collect", lambda *a: pytest.fail("No acquisition allowed"))
    with pytest.raises(FileExistsError):
        worker.main()
    assert output.read_text(encoding="utf-8") == "keep"


def test_cli_missing_comparison_inputs_fails_before_read(worker: ModuleType, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "new.json"
    monkeypatch.setattr("sys.argv", ["test", "--mode", "compare", "--output", str(output)])
    with pytest.raises(SystemExit) as caught:
        worker.main()
    assert caught.value.code == 2
    assert not output.exists()
