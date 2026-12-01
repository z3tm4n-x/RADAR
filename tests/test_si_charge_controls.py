"""Portable charge-ablation feature gates and offline replay; no live enum7 calls."""
from __future__ import annotations

from copy import deepcopy
import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from test_si_threshold_controls import Backend, FakeProjectile, Material, controls, source


HEADER = "#ifndef BUILD_CONFIG_H\n#define BUILD_CONFIG_H\n/* #undef GLOBAL */\n#endif\n"
CALCULATIONS = "double z_eff_atima14(double z){\ndouble qmean = 0.0;\n#ifdef GLOBAL\n qmean=92;\n#else\n assert(false);\n#endif\n return qmean;}"
CONFIG = "enum z_eff_type {none = 0, pierce_blann = 1, atima14 = 7\n};"


@pytest.fixture(scope="module")
def worker() -> ModuleType:
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return importlib.import_module("probe_si_charge_controls")


class ChargeBackend(Backend):
    def __init__(self, module: ModuleType):
        super().__init__(module)
        self.charge_codes: list[int] = []

    def dedx(self, p: FakeProjectile, m: Material, c: Any) -> float:
        assert c.z_effective in (0, 1), "Unsupported native enum must never be invoked."
        base = super().dedx(p, m, c)
        sn = self.worker.native.nuclear_stopping(92, 238., 14, 28.0855, p.energy)
        return float((base-sn)*1.01+sn) if c.z_effective == 0 else base

    def z_effective(self, p: FakeProjectile, t: Any, c: Any) -> float:
        self.charge_codes.append(c.z_effective)
        assert c.z_effective in (0, 1), "Unsupported native enum must never be invoked."
        return 92. if c.z_effective == 0 else 90.


@pytest.fixture
def data(worker: ModuleType, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(worker.prior, "_elemental_i_values", lambda: {13: 166., 14: 173.})
    monkeypatch.setattr(worker, "_elemental_i_values", lambda: {13: 166., 14: 173.})
    plan = worker.prior.make_plan(controls(worker.prior))
    previous = worker.prior.evaluate(Backend(worker.prior), plan, source())
    return {"previous": previous, "plan": plan, "source": source(),
        "features": worker.feature_policy(HEADER, CALCULATIONS, CONFIG), "source_pins": {"fixed": "b"*64}}


def make_report(worker: ModuleType, data: dict[str, Any]) -> dict[str, Any]:
    result = worker.evaluate(ChargeBackend(worker), data)
    state = {"test_snapshot": "a"*64}
    return {"schema_version": "radar.si_charge_controls.v1", **worker.FLAGS,
        "stopping_units": "whole_ion_MeV_cm2_g", "python": "synthetic", "backend_info_literal": "synthetic",
        "prior_threshold_report_sha256": worker.PRIOR_SHA, "snapshot_before": state, "snapshot_after": state,
        "atima14_availability": data["features"], "source_and_resource_sha256": data["source_pins"],
        "input_spectrum_sha256": worker.io.digest(worker.io.encode(data["source"])), **result}


def test_feature_gate_never_infers_support_from_enum(worker: ModuleType) -> None:
    result = worker.feature_policy(HEADER, CALCULATIONS, CONFIG)
    assert result["available"] is False and result["native_calls_performed"] == 0
    assert result["global_declared_enabled"] is False and result["enum_value"] == 7
    assert result["backend_info_is_not_feature_detection"] is True


@pytest.mark.parametrize("mutation", ["enabled", "unmarked", "source_assert", "source_ifdef", "source_initial", "enum"])
def test_changed_feature_support_requires_new_review(worker: ModuleType, mutation: str) -> None:
    h, c, conf = HEADER, CALCULATIONS, CONFIG
    if mutation == "enabled":
        h += "#define GLOBAL\n"
    elif mutation == "unmarked":
        h = "#undef GLOBAL\n"
    elif mutation == "source_assert":
        c = c.replace("assert(false);", "return 1;")
    elif mutation == "source_ifdef":
        c = c.replace("#ifdef GLOBAL", "#ifdef DIFFERENT")
    elif mutation == "source_initial":
        c = c.replace("qmean = 0.0", "qmean = 1.0")
    else:
        conf = conf.replace("atima14 = 7", "atima14 = 8")
    with pytest.raises(ValueError):
        worker.feature_policy(h, c, conf)


def test_disabled_header_comment_is_not_active_define(worker: ModuleType) -> None:
    result = worker.feature_policy(HEADER+"/* #define GLOBAL */\n// #define GLOBAL\n", CALCULATIONS, CONFIG)
    assert result["available"] is False


def test_charge_only_change_local_roots_and_source_effect(worker: ModuleType, data: dict[str, Any]) -> None:
    b = ChargeBackend(worker)
    r = worker.evaluate(b, data)
    assert set(b.charge_codes) == {0, 1}
    assert len(r["rows"]) == 9 and r["native_sample_count"] <= 512
    assert r["roots"]["pierce_blann"] == data["previous"]["native_crossing"]
    assert r["roots"]["bare"]["root_midpoint_mev_per_source_a"] == pytest.approx(15000*1.01/17.5, abs=1e-8)
    for row in r["rows"]:
        p, bvalues = (row["variants"][v] for v in ("pierce_blann", "bare"))
        assert bvalues["effective_charge"] == 92 and p["effective_charge"] == 90
        assert bvalues["electronic_mev_cm2_g"] == pytest.approx(p["electronic_mev_cm2_g"]*1.01)
        assert p["nuclear_mev_cm2_g"] == bvalues["nuclear_mev_cm2_g"]
    assert r["configurations"]["bare"] == {**r["configurations"]["pierce_blann"], "z_effective": 0}
    assert r["source_boundary_effect"]["bare_minus_pierce_blann_boundary_contribution"] > 0
    assert r["source_boundary_effect"]["bare_minus_pierce_blann_boundary_contribution"] < 1


def test_unavailable_policy_cannot_be_enabled_at_runtime(worker: ModuleType, data: dict[str, Any]) -> None:
    data["features"]["available"] = True
    b = ChargeBackend(worker)
    with pytest.raises(ValueError):
        worker.evaluate(b, data)
    assert b.calls == [] and b.charge_codes == []


def test_offline_validation_roundtrip_no_native_import(worker: ModuleType, data: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    r = make_report(worker, data)
    def forbidden() -> None:
        raise AssertionError("Native backend loading during offline validation")
    monkeypatch.setattr(worker.native, "load_backend", forbidden)
    worker.validate_report(r, data, {"test_snapshot": "a"*64})


@pytest.mark.parametrize("mutation", ["flag", "zero_not_false", "status", "prior", "units", "snapshot", "feature",
    "config", "nonrad", "material", "source", "source_pins", "backend", "missing_anchor", "duplicate_anchor",
    "unsupported_variant", "charge", "nuclear", "radiative", "electronic", "sample_count", "duplicate_sample",
    "reverse_samples", "root", "local_check", "source_effect"])
def test_modified_report_rejected(worker: ModuleType, data: dict[str, Any], mutation: str) -> None:
    r = deepcopy(make_report(worker, data))
    if mutation == "flag":
        r["physical_accuracy_verified"] = True
    elif mutation == "zero_not_false":
        r["physical_accuracy_verified"] = 0
    elif mutation == "status":
        r["status"] = "COMPLETE"
    elif mutation == "prior":
        r["prior_threshold_report_sha256"] = "0"*64
    elif mutation == "units":
        r["stopping_units"] = "MeV_cm2_mg"
    elif mutation == "snapshot":
        r["snapshot_after"] = {}
    elif mutation == "feature":
        r["atima14_availability"]["native_calls_performed"] = 1
    elif mutation == "config":
        r["configurations"]["bare"]["corrections"] = 2
    elif mutation == "nonrad":
        r["nonradiative_configurations"]["bare"]["corrections"] = 0
    elif mutation == "material":
        r["material"]["atomic_mass_u"] = 28.
    elif mutation == "source":
        r["input_spectrum_sha256"] = "0"*64
    elif mutation == "source_pins":
        r["source_and_resource_sha256"] = {}
    elif mutation == "backend":
        r["backend_info_literal"] = ""
    elif mutation == "missing_anchor":
        r["rows"].pop()
    elif mutation == "duplicate_anchor":
        r["rows"][1] = r["rows"][0]
    elif mutation == "unsupported_variant":
        r["rows"][0]["variants"]["atima14"] = {}
    elif mutation in ("charge", "nuclear", "radiative", "electronic"):
        field = {"charge": "effective_charge", "nuclear": "nuclear_mev_cm2_g", "radiative": "radiative_mev_cm2_g", "electronic": "electronic_mev_cm2_g"}[mutation]
        r["native_samples"][0]["values"][field] += 1.
    elif mutation == "sample_count":
        r["native_sample_count"] += 1
    elif mutation == "duplicate_sample":
        r["native_samples"][1] = r["native_samples"][0]
    elif mutation == "reverse_samples":
        r["native_samples"].reverse()
    elif mutation == "root":
        r["roots"]["bare"]["root_midpoint_mev_per_source_a"] += .1
    elif mutation == "local_check":
        r["local_descending_sample_checks"]["bare"]["uniform_monotonicity_claim"] = True
    else:
        r["source_boundary_effect"]["bare_minus_pierce_blann_boundary_contribution"] *= 157788000
    with pytest.raises((ValueError, KeyError)):
        worker.validate_report(r, data, {"test_snapshot": "a"*64})


def test_read_verified_hash_gate_and_offline_loader(worker: ModuleType, data: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    r = make_report(worker, data)
    p = tmp_path / "report.json"
    worker.io.write_new(p, r)
    sha = worker.native.sha256(p)
    monkeypatch.setattr(worker, "inputs", lambda: data)
    monkeypatch.setattr(worker, "snapshot", lambda: {"test_snapshot": "a"*64})
    assert worker.read_verified(p, sha) == r
    with pytest.raises(ValueError):
        worker.read_verified(p, "0"*64)


def test_cli_refuses_overwrite(worker: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    p = tmp_path / "existing.json"
    p.write_text("original", encoding="utf-8")
    monkeypatch.setattr(worker.sys, "argv", ["probe", "--output", str(p)])
    with pytest.raises(FileExistsError):
        worker.main()
    assert p.read_text(encoding="utf-8") == "original"
