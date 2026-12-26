"""Portable synthetic bundle checks: no native CATIMA or retained outputs needed.

Invented constant stopping tests the data contract, never physical accuracy.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from radar.shielding import catima_dataset as data
from radar.shielding.catima_hze import CatimaStoppingRow


def _row(ion: dict[str, Any], material: int, energy: float) -> dict[str, Any]:
    return {
        "z": ion["z"], "mass_parameter_u": ion["mass_parameter_u"], "material_z": material,
        "energy_mev_per_nucleon": energy, "stopping_electronic_mev_cm2_g": 100.,
        "stopping_nuclear_mev_cm2_g": 1.,
        "stopping_radiative_mev_cm2_g": 1. if energy > data.THRESHOLD else 0.,
    }


@pytest.fixture(scope="module")
def bundle() -> dict[str, Any]:
    ions = data.current_projectiles()
    grid = data.expected_grid(100)
    hashes = {"synthetic/not_a_physical_source.py": "a" * 64}
    return {
        "schema_version": data.SCHEMA, **data.POLICIES,
        "source_base_sha256": data.BASE_SHA256[100], "source_manifest_sha256": data.MANIFEST_SHA256,
        "points_per_decade": 100, "energies_mev_per_nucleon": list(grid),
        "projectiles": ions, "materials": deepcopy(data.MATERIALS),
        "backend_configuration": dict(data.CONFIG),
        "nonradiative_configuration": {**data.CONFIG, "corrections": 8},
        "backend_info_literal": "CATIMA version = 1.7\n", "source_pins": dict(data.SOURCE_PINS),
        "historical_production_sha256": dict(hashes), "source_manifest_files_sha256": dict(hashes),
        "generator_sha256": dict(hashes), "limitations": list(data.LIMITATIONS),
        "mass_diagnostics": [{
            "z": ion["z"], "mass_parameter_u": ion["mass_parameter_u"],
            "backend_reference_mass_u": ion["mass_parameter_u"], "ls_mass_linear_weight": 0.,
            "ls_mass_extrapolation": False, "physical_isotope_assignment_verified": False,
        } for ion in ions],
        "generation_checks": {"exact_threshold_samples": 168, "right_limit_samples": 168,
                              "max_base_relative_difference": 0.,
                              "max_si_electronic_right_relative_difference": 0.},
        "rows": [_row(ion, m, e) for m in (13, 14) for ion in ions for e in grid],
        "threshold_rechecks": [_row(ion, m, data.THRESHOLD) for m in (13, 14) for ion in ions],
        "right_limits": [_row(ion, m, data.RIGHT_LIMIT_ENERGY) for m in (13, 14) for ion in ions],
    }


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/build_catima_runtime_bundle.py"
    spec = importlib.util.spec_from_file_location("catima_runtime_bundle_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, raw: dict[str, Any]) -> str:
    payload = (json.dumps(raw, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def test_complete_portable_load_without_native_or_historical_files(
    bundle: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, generator: ModuleType,
) -> None:
    forbidden = Mock(side_effect=AssertionError("Native programs must not load"))
    monkeypatch.setattr(generator.native, "load_backend", forbidden)
    path = tmp_path / "portable.json"
    digest = _write(path, bundle)
    result = data.load_catima_hze_dataset(path, expected_sha256=digest)
    forbidden.assert_not_called()
    assert result.sha256 == digest and len(result.tables_by_z) == 84
    assert not result.normative_export_allowed
    assert result.manifest["status"] == "INCOMPLETE"
    assert result.manifest["mass_diagnostics"] == bundle["mass_diagnostics"]
    assert result.manifest["limitations"] == data.LIMITATIONS
    assert "rows" not in result.manifest and "right_limits" not in result.manifest
    for z, table in result.tables_by_z.items():
        assert table.z == z and len(table.rows) == 1408
        assert table.right_limit_al.energy_mev_per_nucleon == data.RIGHT_LIMIT_ENERGY
        assert table.al_energy[0] == .01 and table.al_energy[-1] == 100000.
        assert data.RIGHT_LIMIT_ENERGY not in table.al_energy
        assert table.dataset_ref == f"catima-runtime:sha256:{digest};Z={z}"
        assert not table.normative_export_allowed
    with pytest.raises(TypeError):
        result.tables_by_z[2] = result.tables_by_z[2]  # type: ignore[index]


@pytest.mark.parametrize("density,count", [(100, 704), (200, 1404)])
def test_canonical_full_grid(density: int, count: int) -> None:
    grid = data.expected_grid(density)
    assert len(grid) == count
    assert grid[0] == .01 and grid[-1] == 100000.
    assert data.THRESHOLD in grid and data.RIGHT_LIMIT_ENERGY not in grid
    assert all(a < b for a, b in zip(grid, grid[1:]))
    assert set(data.expected_grid(100)) <= set(data.expected_grid(200))


@pytest.mark.parametrize("density", [True, 100., 0, 50, 400, "100"])
def test_unsupported_grid_rejected(density: Any) -> None:
    with pytest.raises(ValueError):
        data.expected_grid(density)


@pytest.mark.parametrize("key,value", [
    ("normative_export_allowed", True), ("physical_accuracy_verified", True),
    ("physical_mass_policy_qualified", True), ("absolute_range_origin_verified", True),
    ("source_to_binary_build_verified", True), ("status", "COMPLETE"),
    ("source_base_sha256", "b" * 64), ("source_manifest_sha256", "b" * 64),
    ("points_per_decade", True), ("backend_info_literal", "CATIMA version = 1.91\n"),
    ("stopping_units", "per_nucleon_MeV_cm2_g"), ("limitations", []),
    ("rows", []), ("threshold_rechecks", []), ("right_limits", []),
    ("mass_diagnostics", []),
])
def test_metadata_or_missing_matrix_rejected(bundle: dict[str, Any], key: str, value: Any) -> None:
    with pytest.raises(ValueError):
        data.validate_bundle_content({**bundle, key: value})


@pytest.mark.parametrize("section,index,key,value", [
    ("projectiles", 0, "mass_parameter_u", 4),
    ("projectiles", 0, "z", 2.),
    ("projectiles", 0, "source_membership", ["GCR"]),
    ("materials", 0, "density_g_cm3", 2.7),
    ("mass_diagnostics", 0, "ls_mass_linear_weight", True),
    ("mass_diagnostics", 0, "ls_mass_extrapolation", True),
    ("mass_diagnostics", 0, "physical_isotope_assignment_verified", True),
    ("mass_diagnostics", 0, "backend_reference_mass_u", 1e-320),
    ("rows", 0, "z", True), ("rows", 0, "mass_parameter_u", 5.),
    ("rows", 0, "material_z", 14), ("rows", 0, "energy_mev_per_nucleon", .02),
    ("rows", 0, "stopping_electronic_mev_cm2_g", float("nan")),
    ("rows", 0, "stopping_nuclear_mev_cm2_g", -1.),
    ("rows", 0, "stopping_nuclear_mev_cm2_g", 10**1000),
    ("rows", 0, "stopping_radiative_mev_cm2_g", 1.),
    ("threshold_rechecks", 0, "stopping_electronic_mev_cm2_g", 101.),
    ("right_limits", 0, "energy_mev_per_nucleon", 50000.),
    ("right_limits", 84, "stopping_electronic_mev_cm2_g", 101.),
])
def test_row_identity_physical_flags_or_evidence_rejected(
    bundle: dict[str, Any], section: str, index: int, key: str, value: Any,
) -> None:
    records = list(bundle[section])
    records[index] = {**records[index], key: value}
    with pytest.raises(ValueError):
        data.validate_bundle_content({**bundle, section: records})


@pytest.mark.parametrize("path", ["../escape.py", "/absolute.py", "C:/absolute.py", "a\\b", "bad\0path"])
def test_provenance_never_accepts_unsafe_paths(bundle: dict[str, Any], path: str) -> None:
    with pytest.raises(ValueError, match="portable relative"):
        data.validate_bundle_content({**bundle, "historical_production_sha256": {path: "a" * 64}})


def test_config_boolean_alias_and_forged_check_are_rejected(bundle: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        data.validate_bundle_content({**bundle, "backend_configuration": {**data.CONFIG, "z_effective": True}})
    checks = {**bundle["generation_checks"], "max_base_relative_difference": 1e-15}
    with pytest.raises(ValueError, match="generation checks"):
        data.validate_bundle_content({**bundle, "generation_checks": checks})


@pytest.mark.parametrize("payload", [b'{"schema_version":"a","schema_version":"b"}', b'{"x":NaN}'])
def test_strict_json_rejects_duplicate_or_nonfinite(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "invalid.json"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="Duplicate|Nonfinite"):
        data.load_catima_hze_dataset(path, expected_sha256=hashlib.sha256(payload).hexdigest())


def test_digest_is_checked_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / "not_json"
    path.write_bytes(b"not JSON")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        data.load_catima_hze_dataset(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="lowercase SHA256"):
        data.load_catima_hze_dataset(path, expected_sha256="X" * 64)


def _backend() -> SimpleNamespace:
    class Config(SimpleNamespace):
        def get(self) -> dict[str, Any]:
            return vars(self).copy()

    def material(z: int) -> SimpleNamespace:
        expected = next(m for m in data.MATERIALS if m["z"] == z)
        return SimpleNamespace(
            get_element=lambda _i: SimpleNamespace(Z=z, A=expected["atomic_mass_u"], stn=1),
            ncomponents=lambda: 1, density=lambda: expected["density_g_cm3"],
        )

    return SimpleNamespace(Config=Config, get_material=material, catima_info=lambda: "CATIMA version = 1.7\n")


def test_builder_preserves_full_base_and_both_guard_materials(
    bundle: dict[str, Any], generator: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = {
        "points_per_decade": 100, "backend_info_literal": bundle["backend_info_literal"],
        "source_pins": bundle["source_pins"], "manifest_sha256": data.MANIFEST_SHA256,
        "production_resources_sha256": bundle["historical_production_sha256"],
        "manifest": {"source_files_sha256_before": bundle["source_manifest_files_sha256"]},
        "datasets": {data.SOURCE_POLICY: {
            "projectiles": bundle["projectiles"], "materials": bundle["materials"],
            "mass_diagnostics": bundle["mass_diagnostics"],
            "rows": [{**row, "range_g_cm2": row["energy_mev_per_nucleon"]} for row in bundle["rows"]],
        }},
    }
    calls = []

    def sample(_backend: Any, **kwargs: Any) -> CatimaStoppingRow:
        calls.append((kwargs["ion"]["z"], kwargs["material_z"], kwargs["energy"]))
        return CatimaStoppingRow(**_row(kwargs["ion"], kwargs["material_z"], kwargs["energy"]))

    monkeypatch.setattr(generator, "_sample", sample)
    first = generator.build_bundle(raw, _backend())
    second = generator.build_bundle(raw, _backend())
    assert first == second
    assert len(calls) == 2 * (len(bundle["rows"]) + 336)
    assert len(set(calls)) == len(bundle["rows"]) + 168
    assert first["rows"] == bundle["rows"]
    assert first["mass_diagnostics"] == bundle["mass_diagnostics"]
    assert first["right_limits"] == bundle["right_limits"]
    assert all("range_g_cm2" not in row for row in first["rows"] + first["right_limits"])
    data.validate_bundle_content(first)
    raw["datasets"][data.SOURCE_POLICY]["rows"][1]["stopping_nuclear_mev_cm2_g"] = 2.
    with pytest.raises(ValueError, match="Native CATIMA mismatch"):
        generator.build_bundle(raw, _backend())


def test_replay_payload_keeps_all_but_the_live_generator(
    generator: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = {"points_per_decade": 100, "source_manifest_files_sha256": {"a": "x"},
           "rows": [1., 2.], "generator_sha256": {"wrapper.py": "a" * 64}}
    expected = hashlib.sha256(
        b'{"points_per_decade":100,"rows":[1.0,2.0],"source_manifest_files_sha256":{"a":"x"}}\n'
    ).hexdigest()
    monkeypatch.setitem(generator.CONTENT_SHA256, 100, expected)
    assert generator._verify_content(raw) == expected
    assert generator._verify_content({**raw, "generator_sha256": {"new.py": "b" * 64}}) == expected
    for changed in ({"rows": [1, 2.]}, {"source_manifest_files_sha256": {"a": "y"}}):
        with pytest.raises(ValueError, match="runtime content"):
            generator._verify_content({**raw, **changed})


def test_mass_replay_allows_only_reviewed_code_and_identical_inventory(
    generator: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, reviewed = next(iter(generator.REVIEWED_SOURCE_SHA256.items()))
    archive = tmp_path / "outputs" / "stopping_mass_manifest_20261031.json"
    archive.parent.mkdir()
    old = {path: "a" * 64, "data.csv": "b" * 64}
    saved = {
        "candidate_expected_sha256": "c" * 64,
        "candidate_path": "old/location/candidate.json",
        "projectiles": data.current_projectiles(), "declared_zero_sources": [84],
        "source_files_sha256_before": old, "source_files_sha256_after": old,
    }
    digest = _write(archive, saved)
    raw = {"manifest_sha256": digest, "manifest": saved}
    live = {**old, path: reviewed}
    active = {**saved, "candidate_path": "new/location/candidate.json",
              "source_files_sha256_before": live, "source_files_sha256_after": live}
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setattr(data, "MANIFEST_SHA256", digest)
    monkeypatch.setattr(generator.manifest_builder, "build_manifest", lambda *a, **k: active)
    assert generator._verify_manifest(raw) == saved
    for key in (path, "data.csv"):
        with monkeypatch.context() as context:
            context.setitem(live, key, "d" * 64)
            with pytest.raises(ValueError, match="Unreviewed"):
                generator._verify_manifest(raw)
    for field in ("projectiles", "declared_zero_sources"):
        with monkeypatch.context() as context:
            context.setitem(active, field, [])
            with pytest.raises(ValueError, match="current OST mass inventory"):
                generator._verify_manifest(raw)
    with pytest.raises(ValueError, match="embedded mass manifest"):
        generator._verify_manifest({**raw, "manifest": active})
    archive.write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        generator._verify_manifest(raw)


def test_sample_uses_same_nonradiative_subtraction_without_fake_range(
    generator: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend()
    backend.Projectile = lambda *_args: SimpleNamespace(T=lambda _e: None)
    backend.dedx = lambda _p, _m, config: 101. if config.corrections == 8 else 102.
    monkeypatch.setattr(generator.native, "nuclear_stopping", lambda *_args: 1.)
    result = generator._sample(
        backend, ion=data.current_projectiles()[0], material=backend.get_material(13), material_z=13,
        energy=data.RIGHT_LIMIT_ENERGY, config=generator.native.configuration(backend),
        nonrad_config=generator.native.configuration(backend, no_radiative=True),
    )
    assert result.stopping_electronic_mev_cm2_g == 100.
    assert result.stopping_nuclear_mev_cm2_g == result.stopping_radiative_mev_cm2_g == 1.
    assert set(asdict(result)) == data.ROW_FIELDS


def test_builder_cannot_overwrite_and_rejects_unpinned_raw_before_native(
    generator: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = tmp_path / "preserved.json"
    existing.write_bytes(b"preserved")
    forbidden = Mock(side_effect=AssertionError("No native call allowed"))
    monkeypatch.setattr(generator.native, "load_backend", forbidden)
    with pytest.raises(FileExistsError):
        generator.main(["--output", str(existing)])
    with pytest.raises(ValueError, match="base SHA256 mismatch"):
        generator.read_base(existing, points_per_decade=100)
    assert existing.read_bytes() == b"preserved"
    forbidden.assert_not_called()
