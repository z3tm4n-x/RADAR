"""Package an authenticated full-roster CATIMA base with one-sided threshold data.

Run under the retained CPython 3.12/native wheel. Replay every stopping
component against the pinned base and both sides of the radiative threshold.
Existing raw reports and their historical hashes remain unchanged.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_stopping_mass_manifest as manifest_builder  # noqa: E402
import generate_catima_candidate as native  # noqa: E402
import validate_parameterized_stopping as prior  # noqa: E402
from radar.shielding import catima_dataset as data  # noqa: E402
from radar.shielding.catima_hze import CatimaStoppingRow  # noqa: E402
from radar.validation.parameterized_stopping import ParameterizedStoppingRow  # noqa: E402

IMPLEMENTATION_PATHS = (
    "scripts/build_catima_runtime_bundle.py", "scripts/generate_catima_candidate.py",
    "scripts/generate_parameterized_stopping.py", "scripts/validate_parameterized_stopping.py",
    "src/radar/shielding/catima_dataset.py", "src/radar/shielding/catima_hze.py",
)
# SHA256 of each 2026-12-01 runtime bundle serialized without generator_sha256.
# The current verifier must identify itself, not claim to be the old code.
CONTENT_SHA256 = {
    100: "8e5758827227070b38ae923738075d39fcfb51056b66cf458b78c43e731d32e3",
    200: "6aef487f72cd77426d0e7c515e6afd657de409ef09ecf1056e09f153581a3e0a",
}
# Reviewed source updates since the mass campaign, in addition to the files
# pinned by its manifest. This is not a blanket exemption for Python files.
REVIEWED_SOURCE_SHA256 = {
    # c236a7b: NEK He intensity coefficient and provenance only. All 84
    # projectiles, masses and zero-source records must still match the archive.
    "src/radar/gcr/parameters.py": "1bdd660640817afb7dfcea30f529c51265ebccdf6e482e94bc33cb183fc3a2a0",
    "src/radar/sep/hze_spectrum.py": "b404090b09f581725398587ecbf91fd3d218f8665e76b80a1629d101a9531196",
    "src/radar/data/integrity.py": "5147b4c3fdeff50b3c071db2802df867b9f5b790560193ff7db0724754e5834c",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _implementation_hashes() -> dict[str, str]:
    return {**manifest_builder._source_hashes(),
            **{path: sha256(ROOT / path) for path in IMPLEMENTATION_PATHS}}


def _serialize(report: dict[str, Any]) -> bytes:
    return (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _verify_content(report: dict[str, Any]) -> str:
    payload = _serialize({k: v for k, v in report.items() if k != "generator_sha256"})
    digest = hashlib.sha256(payload).hexdigest()
    if digest != CONTENT_SHA256[report["points_per_decade"]]:
        raise ValueError("CATIMA runtime content differs from the frozen reference.")
    return digest


def _verify_manifest(raw: dict[str, Any]) -> dict[str, Any]:
    """Authenticate the archived experiment; rebuild the *current* OST mass inventory."""
    # Never follow absolute workstation paths recorded in historical files.
    archive = ROOT / "outputs" / "stopping_mass_manifest_20261031.json"
    candidate = ROOT / "outputs" / "ion_stopping_candidate_r3_200_20261031.json"
    payload = archive.read_bytes()
    if (raw["manifest_sha256"] != data.MANIFEST_SHA256
            or hashlib.sha256(payload).hexdigest() != data.MANIFEST_SHA256):
        raise ValueError("Retained mass manifest SHA256 mismatch.")
    saved: dict[str, Any] = json.loads(
        payload, object_pairs_hook=data.unique_object, parse_constant=data.reject_constant,
    )
    data._exact(raw["manifest"], saved, "embedded mass manifest")
    current = manifest_builder.build_manifest(
        candidate, expected_candidate_sha256=saved["candidate_expected_sha256"],
    )
    # Only location and the before/after hashes of source files are historical.
    # Compare every other field, including zero species, A/Q, flags and pilot IDs.
    for fields in (saved, current):
        pins = fields["source_files_sha256_before"]
        data._hash_map(pins)
        data._exact(fields["source_files_sha256_after"], pins, "stable source inventory")
    archived = saved["source_files_sha256_before"]
    live = current["source_files_sha256_before"]
    if archived.keys() != live.keys():
        raise ValueError("Mass inventory source file set changed.")
    for path, digest in live.items():
        if digest not in (archived[path], REVIEWED_SOURCE_SHA256.get(path)):
            raise ValueError(f"Unreviewed mass inventory source: {path}")
    historical = {"candidate_path", "source_files_sha256_before", "source_files_sha256_after"}
    data._exact({k: v for k, v in current.items() if k not in historical},
                {k: v for k, v in saved.items() if k not in historical}, "current OST mass inventory")
    data._exact(saved["projectiles"], data.current_projectiles(), "base/current roster")
    return saved


def read_base(path: Path, *, points_per_decade: int) -> dict[str, Any]:
    """Authenticate fixed retained raw data without relabelling historical code hashes."""
    data.expected_grid(points_per_decade)
    expected = data.BASE_SHA256[points_per_decade]
    if path.stat().st_size > 100_000_000:
        raise ValueError("CATIMA raw dataset exceeds the supported size.")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Retained CATIMA base SHA256 mismatch.")
    raw = json.loads(payload, object_pairs_hook=data.unique_object, parse_constant=data.reject_constant)
    raw = prior._object(raw, prior._RAW_FIELDS, "Retained raw CATIMA")
    data._exact(raw["schema_version"], "radar.parameterized_stopping.raw.v1", "raw schema")
    for flag in prior._FALSE_RAW_FLAGS:
        data._exact(raw[flag], False, flag)
    for key, value in prior._CONVENTIONS.items():
        data._exact(raw[key], value, key)
    data._exact(raw["points_per_decade"], points_per_decade, "base density")
    data._exact(raw["energies_mev_per_nucleon"], list(data.expected_grid(points_per_decade)), "base grid")
    data._exact(raw["material_atomic_numbers"], [13, 14], "raw material roster")
    data._exact(raw["range_origin_energy_mev_per_nucleon"], .001, "historical range origin")
    data._exact(raw["source_pins"], data.SOURCE_PINS, "raw source pins")
    data._exact(raw["backend_info_literal"], "CATIMA version = 1.7\n", "raw literal backend")
    manifest = _verify_manifest(raw)
    datasets = prior._object(raw["datasets"], set(prior._POLICIES), "raw datasets")
    dataset = prior._object(datasets[data.SOURCE_POLICY], prior._DATASET_FIELDS, "source dataset")
    data._exact(dataset["mass_policy"], data.SOURCE_POLICY, "source mass policy")
    data._exact(dataset["normative_export_allowed"], False, "dataset release")
    data._exact(dataset["projectiles"], manifest["projectiles"], "dataset roster")
    data._exact(dataset["materials"], data.MATERIALS, "base materials")
    data._exact(dataset["backend_configuration"], data.CONFIG, "base configuration")
    data._exact(dataset["nonradiative_configuration"], {**data.CONFIG, "corrections": 8}, "base no-rad")
    prior._check_generation_diagnostics(dataset, manifest["projectiles"], raw["energies_mev_per_nucleon"])
    data._hash_map(raw["production_resources_sha256"])
    data._hash_map(raw["generator_hashes"])
    # Generator bytes produced the pinned base and still belong to that
    # generation identity; current runtime-wrapper bytes are recorded separately.
    for relative, expected_generator in raw["generator_hashes"].items():
        if sha256(ROOT / relative) != expected_generator:
            raise ValueError(f"Retained base generator changed: {relative}")
    return raw


def _sample(
    backend: Any, *, ion: dict[str, Any], material: Any, material_z: int,
    energy: float, config: Any, nonrad_config: Any,
) -> CatimaStoppingRow:
    projectile = backend.Projectile(ion["mass_parameter_u"], ion["z"], ion["z"])
    projectile.T(energy)
    target_a = material.get_element(0).A
    total = backend.dedx(projectile, material, config)
    nonradiative = backend.dedx(projectile, material, nonrad_config)
    nuclear = native.nuclear_stopping(ion["z"], ion["mass_parameter_u"], material_z, target_a, energy)
    if any(not isfinite(v) or v <= 0 for v in (total, nonradiative, nuclear)):
        raise ValueError("Invalid native threshold stopping; clipping is forbidden.")
    return CatimaStoppingRow(
        z=ion["z"], mass_parameter_u=ion["mass_parameter_u"], material_z=material_z,
        energy_mev_per_nucleon=energy,
        stopping_electronic_mev_cm2_g=nonradiative - nuclear,
        stopping_nuclear_mev_cm2_g=nuclear,
        stopping_radiative_mev_cm2_g=total - nonradiative,
    )


def build_bundle(raw: dict[str, Any], backend: Any) -> dict[str, Any]:
    """Build deterministic data; caller owns byte/source authentication and output I/O."""
    dataset = raw["datasets"][data.SOURCE_POLICY]
    config = native.configuration(backend)
    nonrad = native.configuration(backend, no_radiative=True)
    data._exact(config.get(), data.CONFIG, "native configuration")
    data._exact(nonrad.get(), {**data.CONFIG, "corrections": 8}, "native no-rad configuration")
    data._exact(backend.catima_info(), raw["backend_info_literal"], "native literal info")
    materials = {z: backend.get_material(z) for z in (13, 14)}
    for expected in data.MATERIALS:
        material = materials[expected["z"]]
        target = material.get_element(0)
        if (material.ncomponents() != 1 or target.Z != expected["z"] or target.stn != 1
                or target.A != expected["atomic_mass_u"] or material.density() != expected["density_g_cm3"]):
            raise ValueError("Native target identity differs from authenticated base.")
    grid = data.expected_grid(raw["points_per_decade"])
    ions = dataset["projectiles"]
    if not isinstance(dataset["rows"], list) or len(dataset["rows"]) != len(grid) * len(ions) * 2:
        raise ValueError("Incomplete retained base rows.")
    rows = []
    threshold: dict[tuple[int, int], CatimaStoppingRow] = {}
    index = 0
    for material_z in (13, 14):
        for ion in ions:
            for energy in grid:
                value = dataset["rows"][index]
                index += 1
                if not isinstance(value, dict) or set(value) != data.ROW_FIELDS | {"range_g_cm2"}:
                    raise ValueError("Changed retained raw row fields.")
                historical = ParameterizedStoppingRow(**value)
                if (historical.z != ion["z"] or historical.mass_parameter_u != ion["mass_parameter_u"]
                        or historical.material_z != material_z or historical.energy_mev_per_nucleon != energy):
                    raise ValueError("Changed retained source/material/grid identity.")
                row = _sample(backend, ion=ion, material=materials[material_z], material_z=material_z,
                              energy=energy, config=config, nonrad_config=nonrad)
                if row != CatimaStoppingRow(**{key: value[key] for key in data.ROW_FIELDS}):
                    raise ValueError(f"Native CATIMA mismatch at Z={row.z}, target={material_z}, E={energy}.")
                rows.append(asdict(row))
                if energy == data.THRESHOLD:
                    threshold[ion["z"], material_z] = row
    rechecks: list[dict[str, Any]] = []
    limits: list[dict[str, Any]] = []
    repeat_worst = si_worst = 0.
    for material_z in (13, 14):
        for ion in ions:
            base = threshold[ion["z"], material_z]
            for energy, target_rows in ((data.THRESHOLD, rechecks), (data.RIGHT_LIMIT_ENERGY, limits)):
                row = _sample(backend, ion=ion, material=materials[material_z], material_z=material_z,
                              energy=energy, config=config, nonrad_config=nonrad)
                target_rows.append(asdict(row))
                if energy == data.THRESHOLD:
                    repeat_worst = max(repeat_worst, data.relative_component_difference(base, row))
                elif material_z == 14:
                    si_worst = max(si_worst, abs(row.stopping_electronic_mev_cm2_g /
                                                base.stopping_electronic_mev_cm2_g - 1.))
    if repeat_worst > 1e-12 or si_worst > 1e-12:
        raise ValueError("Threshold replay or electronic-Si right continuity failed; no bundle written.")
    data._exact(config.get(), data.CONFIG, "native final configuration")
    data._exact(nonrad.get(), {**data.CONFIG, "corrections": 8}, "native final no-rad")
    return {
        "schema_version": data.SCHEMA, **data.POLICIES,
        "source_base_sha256": data.BASE_SHA256[raw["points_per_decade"]],
        "source_manifest_sha256": raw["manifest_sha256"],
        "points_per_decade": raw["points_per_decade"], "energies_mev_per_nucleon": list(grid),
        "projectiles": ions, "materials": dataset["materials"],
        "backend_configuration": config.get(), "nonradiative_configuration": nonrad.get(),
        "backend_info_literal": backend.catima_info(), "source_pins": raw["source_pins"],
        "historical_production_sha256": raw["production_resources_sha256"],
        "source_manifest_files_sha256": raw["manifest"]["source_files_sha256_before"],
        "generator_sha256": _implementation_hashes(),
        "mass_diagnostics": dataset["mass_diagnostics"], "limitations": data.LIMITATIONS,
        "generation_checks": {"exact_threshold_samples": len(rechecks), "right_limit_samples": len(limits),
                              "max_base_relative_difference": repeat_worst,
                              "max_si_electronic_right_relative_difference": si_worst},
        "rows": rows, "threshold_rechecks": rechecks, "right_limits": limits,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points-per-decade", type=int, choices=(100, 200), default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    base = ROOT / "outputs" / f"parameterized_stopping_{args.points_per_decade}_20261031.json"
    implementation_before = _implementation_hashes()
    raw = read_base(base, points_per_decade=args.points_per_decade)
    source_before = native.verify_sources()
    data._exact(source_before, data.SOURCE_PINS, "verified source package")
    backend = native.load_backend()
    report = build_bundle(raw, backend)
    data.validate_bundle_content(report)
    _verify_manifest(raw)
    if (source_before != native.verify_sources() or implementation_before != _implementation_hashes()
            or report["generator_sha256"] != implementation_before
            or sha256(base) != data.BASE_SHA256[args.points_per_decade]):
        raise ValueError("Generator/source/base changed during sampling; no bundle written.")
    content_sha256 = _verify_content(report)
    payload = _serialize(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(payload).hexdigest(),
                      "content_sha256": content_sha256,
                      "ions": len(report["projectiles"]), "rows": len(report["rows"]),
                      "generation_checks": report["generation_checks"], "normative_export_allowed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
