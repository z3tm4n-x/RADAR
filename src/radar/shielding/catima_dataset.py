"""Authenticated bounded CATIMA Al/Si tables, independent of SRIM data.

Historical source-code hashes describe generation, not a requirement that every
future RADAR module remain byte-identical. Current source *mass/roster* semantics
are checked separately. No native library is loaded by this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
import hashlib
import json
from math import isfinite, nextafter
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping

from radar.data.integrity import validate_normative_resource_integrity
from radar.gcr.parameters import (
    get_ost_akl_parameters, get_ost_gcr_ion_parameters, get_ost_nek_parameter,
)
from radar.sep.hze_spectrum import load_ost_sep_hze_ion_records
from radar.shielding.catima_hze import CatimaIonStoppingTable, CatimaStoppingRow

SCHEMA = "radar.catima_hze_runtime_bundle.v1"
THRESHOLD = 50000.0
RIGHT_LIMIT_ENERGY = nextafter(THRESHOLD, float("inf"))
SOURCE_POLICY = "source_tabulated_parameter_diagnostic"
BASE_SHA256 = {
    100: "23299c0eb992959f376bbe02bb497b31502d0bf6c215c2de72a2931bfee39fef",
    200: "77810ff713f6421c1900441207b18b54da701d19259f0c6bcc3ed5094a48f309",
}
MANIFEST_SHA256 = "f367a1b5f047451e40ea37d4cb03139ff6cbdb7c7eb9333888b44c11d46250fc"
SOURCE_PINS = {
    "pycatima-1.982-cp312-cp312-win_amd64.whl":
        "24dab5c194e383bdd68df1d6ffbe8e768703169e0178c946232cee239bf1af9c",
    "pycatima-1.982.tar.gz":
        "79f239f8c7425b20fcf19dd756b9cf39b24d970423c2c03da7b43b1ea3395971",
    "catima-v1.91.zip": "c2eabcc1b83d121e82d0cb9a71ed2731198c4e2477492be804fd32bc8e85db4e",
    "source/catima-1.91/src/calculations.cpp":
        "ff08e35799c06cc7b5d0a6c95a73171482c0aac3be6120200ae059f35a3ecbe5",
    "source/catima-1.91/src/catima.cpp":
        "2ef012e5d38a1f7da1fc5e4c04effda1eaa16d0bafdeedc45b33254efec7bcf7",
    "source/catima-1.91/include/catima/config.h":
        "1eeb808d3902368086021366132a9188a51f15c8271dfe9138bf072ef75c6789",
}
CONFIG = {"z_effective": 1, "corrections": 0, "calculation": 1, "low_energy": 0,
          "scattering": 255, "scattering_factor": 1.0}
MATERIALS: list[dict[str, Any]] = [
    {"z": 13, "atomic_mass_u": 26.9815, "density_g_cm3": 2.699},
    {"z": 14, "atomic_mass_u": 28.0855, "density_g_cm3": 2.33},
]
POLICIES = {
    "status": "INCOMPLETE", "normative_export_allowed": False,
    "physical_accuracy_verified": False, "absolute_range_origin_verified": False,
    "physical_mass_policy_qualified": False, "source_to_binary_build_verified": False,
    "source_mass_policy": "literal_source_A_numeric_transport_mass",
    "energy_coordinate_compatibility": "source_MeV_n_numerically_equal_backend_MeV_u_assumed",
    "al_range_policy": "analytic_loglog_total_stopping_integral_anchored_at_first_energy",
    "si_let_component": "electronic",
    "stopping_units": "whole_ion_MeV_cm2_g",
    "energy_support_policy": "bounded_no_extrapolation_no_splice",
    "right_limit_policy": "T_plus_one_binary64_ULP_represents_right_limit_at_T",
    "radiative_threshold_mev_per_source_a": THRESHOLD,
}
LIMITATIONS = [
    "CATIMA is a separate model over the whole declared domain; no SRIM splice.",
    "Literal source A is a numeric transport mass, not an identified isotope.",
    "LS mass interpolation can extrapolate; per-ion diagnostics are retained.",
    "Residual energies below 0.01 MeV/source A remain unresolved, not proven stopped.",
    "No nuclear-reaction attenuation or fragmentation is included.",
    "Source-to-binary build equivalence and independent physical accuracy are not established.",
]
ROW_FIELDS = {"z", "mass_parameter_u", "material_z", "energy_mev_per_nucleon",
              "stopping_electronic_mev_cm2_g", "stopping_nuclear_mev_cm2_g",
              "stopping_radiative_mev_cm2_g"}
COMPONENTS = ("stopping_electronic_mev_cm2_g", "stopping_nuclear_mev_cm2_g",
              "stopping_radiative_mev_cm2_g")
FIELDS = {"schema_version", *POLICIES, "source_base_sha256", "source_manifest_sha256",
          "points_per_decade", "energies_mev_per_nucleon", "projectiles", "materials",
          "backend_configuration", "nonradiative_configuration", "backend_info_literal",
          "source_pins", "historical_production_sha256", "source_manifest_files_sha256",
          "generator_sha256", "generation_checks", "mass_diagnostics", "limitations",
          "rows", "threshold_rechecks", "right_limits"}


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate CATIMA bundle key: {key}")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise ValueError(f"Nonfinite CATIMA JSON constant: {value}")


def _digest(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("A lowercase SHA256 is required.")
    return value


def _hash_map(value: Any) -> None:
    if not isinstance(value, dict) or not value:
        raise ValueError("A nonempty historical/source hash inventory is required.")
    for path, digest in value.items():
        if (not isinstance(path, str) or not path or path.startswith(("/", "\\"))
                or "\\" in path or ":" in path or ".." in path.split("/")
                or any(ord(char) < 32 for char in path)):
            raise ValueError("Hash provenance paths must be safe portable relative paths.")
        _digest(digest)


def _exact(value: Any, expected: Any, label: str) -> None:
    """JSON numeric bool aliases must not satisfy pinned metadata contracts."""
    if type(value) is not type(expected):
        raise ValueError(f"Changed CATIMA {label} type.")
    if isinstance(expected, dict):
        if value.keys() != expected.keys():
            raise ValueError(f"Changed CATIMA {label} fields.")
        for key in expected:
            _exact(value[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, list):
        if len(value) != len(expected):
            raise ValueError(f"Changed CATIMA {label} length.")
        for actual, wanted in zip(value, expected, strict=True):
            _exact(actual, wanted, label)
    elif value != expected:
        raise ValueError(f"Changed CATIMA {label}.")


def expected_grid(points_per_decade: int) -> tuple[float, ...]:
    if type(points_per_decade) is not int or points_per_decade not in BASE_SHA256:
        raise ValueError("Only the authenticated 100/200-per-decade base datasets are supported.")
    return tuple(sorted({10. ** (-2 + i / points_per_decade)
                         for i in range(7 * points_per_decade + 1)} | {10., 30., 300., 50000., 100000.}))


def current_projectiles() -> list[dict[str, Any]]:
    """Read literal positive source populations without rounding an isotope mass."""
    path = "sep_hze/ost_134_1044_2007_b9.csv"
    validate_normative_resource_integrity(path)
    with resources.as_file(resources.files("radar.data.normative").joinpath(path)) as local:
        sep = {ion.z: ion for ion in load_ost_sep_hze_ion_records(local)}
    akl = get_ost_akl_parameters()
    projectiles: list[dict[str, Any]] = []
    for ion in sorted(get_ost_gcr_ion_parameters().values(), key=lambda ion: ion.z):
        if ion.z < 2:
            continue
        nek = get_ost_nek_parameter(ion.z)
        positive = (ion.c > 0 or (nek is not None and nek.ac > 0)
                    or (ion.symbol in akl and akl[ion.symbol].c > 0))
        if ion.z in sep and (sep[ion.z].mass_number != ion.mass_number
                             or sep[ion.z].symbol != ion.symbol):
            raise ValueError("GCR/SEP literal source identities disagree.")
        memberships = ["GCR"]
        if ion.z in sep and sep[ion.z].relative_abundance > 0:
            if not positive:
                raise ValueError("Positive SEP source has no positive GCR counterpart.")
            memberships.append("SEP")
        if positive:
            projectiles.append({"z": ion.z, "symbol": ion.symbol,
                                "mass_parameter_u": ion.mass_number,
                                "source_membership": memberships})
    if len(projectiles) != 84 or sum("SEP" in ion["source_membership"] for ion in projectiles) != 24:
        raise ValueError("The positive OST source roster changed; review this bundle explicitly.")
    return projectiles


def _row(value: Any) -> CatimaStoppingRow:
    if not isinstance(value, dict) or set(value) != ROW_FIELDS:
        raise ValueError("Malformed CATIMA stopping row.")
    for key, item in value.items():
        _finite_number(item, f"row field {key}")
    return CatimaStoppingRow(**value)


def _finite_number(value: Any, label: str) -> None:
    try:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"Nonfinite or nonnumeric CATIMA {label}.")


def relative_component_difference(left: CatimaStoppingRow, right: CatimaStoppingRow) -> float:
    worst = 0.0
    for name in COMPONENTS:
        a, b = getattr(left, name), getattr(right, name)
        if a == 0:
            if b != 0:
                raise ValueError("A zero reference stopping component did not reproduce.")
        else:
            worst = max(worst, abs(b / a - 1.))
    return worst


def _mass_diagnostics(value: Any, ions: list[dict[str, Any]]) -> None:
    if not isinstance(value, list) or len(value) != len(ions):
        raise ValueError("Every source ion needs an explicit LS mass diagnostic.")
    fields = {"z", "mass_parameter_u", "backend_reference_mass_u", "ls_mass_linear_weight",
              "ls_mass_extrapolation", "physical_isotope_assignment_verified"}
    for entry, ion in zip(value, ions, strict=True):
        if not isinstance(entry, dict) or set(entry) != fields:
            raise ValueError("Malformed LS mass diagnostic.")
        _exact(entry["z"], ion["z"], "LS diagnostic Z")
        _exact(entry["mass_parameter_u"], ion["mass_parameter_u"], "LS source mass")
        reference = entry["backend_reference_mass_u"]
        _finite_number(reference, "backend reference mass")
        if reference <= 0:
            raise ValueError("Positive finite backend reference mass is required.")
        expected_weight = (ion["mass_parameter_u"] / reference - 1.) / .05
        _finite_number(expected_weight, "derived LS mass weight")
        _exact(entry["ls_mass_linear_weight"], expected_weight, "LS interpolation weight")
        _exact(entry["ls_mass_extrapolation"], not 0 <= expected_weight <= 1, "LS extrapolation flag")
        _exact(entry["physical_isotope_assignment_verified"], False, "isotope assignment flag")


@dataclass(frozen=True)
class CatimaHzeDataset:
    sha256: str
    tables_by_z: Mapping[int, CatimaIonStoppingTable]
    manifest: Mapping[str, Any]
    normative_export_allowed: bool = field(default=False, init=False)


def validate_bundle_content(raw: Any) -> tuple[
    dict[int, tuple[CatimaStoppingRow, ...]], dict[tuple[int, int], CatimaStoppingRow],
]:
    """Validate complete identities and one-sided evidence; no calculator import."""
    if not isinstance(raw, dict) or set(raw) != FIELDS or raw["schema_version"] != SCHEMA:
        raise ValueError("Unexpected CATIMA runtime schema/fields.")
    for key, value in POLICIES.items():
        _exact(raw[key], value, key)
    grid = expected_grid(raw["points_per_decade"])
    _exact(raw["energies_mev_per_nucleon"], list(grid), "energy grid")
    _exact(raw["source_base_sha256"], BASE_SHA256[raw["points_per_decade"]], "source base SHA")
    _exact(raw["source_manifest_sha256"], MANIFEST_SHA256, "source manifest SHA")
    _exact(raw["projectiles"], current_projectiles(), "current source roster")
    _exact(raw["materials"], MATERIALS, "materials")
    _exact(raw["backend_configuration"], CONFIG, "configuration")
    _exact(raw["nonradiative_configuration"], {**CONFIG, "corrections": 8}, "nonradiative config")
    _exact(raw["backend_info_literal"], "CATIMA version = 1.7\n", "literal backend info")
    _exact(raw["source_pins"], SOURCE_PINS, "source pins")
    _exact(raw["limitations"], LIMITATIONS, "limitations")
    for key in ("historical_production_sha256", "source_manifest_files_sha256", "generator_sha256"):
        _hash_map(raw[key])
    ions = raw["projectiles"]
    _mass_diagnostics(raw["mass_diagnostics"], ions)
    if not isinstance(raw["rows"], list) or len(raw["rows"]) != 2 * len(ions) * len(grid):
        raise ValueError("The full Al/Si source-roster matrix is required.")
    groups: dict[int, list[CatimaStoppingRow]] = {ion["z"]: [] for ion in ions}
    exact_threshold: dict[tuple[int, int], CatimaStoppingRow] = {}
    index = 0
    for material in (13, 14):
        for ion in ions:
            for energy in grid:
                row = _row(raw["rows"][index])
                index += 1
                if (row.z != ion["z"] or row.mass_parameter_u != ion["mass_parameter_u"]
                        or row.material_z != material or row.energy_mev_per_nucleon != energy):
                    raise ValueError("Changed/missing/duplicate CATIMA source, material or energy row.")
                if energy <= THRESHOLD and row.stopping_radiative_mev_cm2_g != 0:
                    raise ValueError("Radiative stopping must be zero at and below its strict threshold.")
                groups[row.z].append(row)
                if energy == THRESHOLD:
                    exact_threshold[row.z, material] = row
    guards: dict[tuple[int, int], CatimaStoppingRow] = {}
    repeat_worst = si_worst = 0.0
    for field_name, energy in (("threshold_rechecks", THRESHOLD), ("right_limits", RIGHT_LIMIT_ENERGY)):
        values = raw[field_name]
        if not isinstance(values, list) or len(values) != 2 * len(ions):
            raise ValueError("Both materials need one threshold recheck and right limit per ion.")
        for value, (material, ion) in zip(values, ((m, ion) for m in (13, 14) for ion in ions), strict=True):
            row = _row(value)
            row_key = row.z, material
            if (row.z != ion["z"] or row.mass_parameter_u != ion["mass_parameter_u"]
                    or row.material_z != material or row.energy_mev_per_nucleon != energy):
                raise ValueError("Changed threshold-side identity or binary64 coordinate.")
            base = exact_threshold[row_key]
            if field_name == "threshold_rechecks":
                repeat_worst = max(repeat_worst, relative_component_difference(base, row))
            else:
                guards[row_key] = row
                if material == 14:
                    si_worst = max(si_worst, abs(row.stopping_electronic_mev_cm2_g /
                                                base.stopping_electronic_mev_cm2_g - 1.))
    if repeat_worst > 1e-12 or si_worst > 1e-12:
        raise ValueError("Native threshold replay or Si electronic continuity check failed.")
    _exact(raw["generation_checks"], {
        "exact_threshold_samples": 168, "right_limit_samples": 168,
        "max_base_relative_difference": repeat_worst,
        "max_si_electronic_right_relative_difference": si_worst,
    }, "generation checks")
    return {z: tuple(rows) for z, rows in groups.items()}, guards


def load_catima_hze_dataset(path: Path, *, expected_sha256: str) -> CatimaHzeDataset:
    """Load exactly the selected portable data, never a native executable or SRIM fallback."""
    _digest(expected_sha256)
    if path.stat().st_size > 100_000_000:
        raise ValueError("CATIMA bundle exceeds the supported size.")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("CATIMA bundle SHA256 mismatch.")
    raw = json.loads(payload, object_pairs_hook=unique_object, parse_constant=reject_constant)
    groups, guards = validate_bundle_content(raw)
    tables = {
        z: CatimaIonStoppingTable.from_rows(rows, right_limit_al=guards[z, 13],
                                            dataset_ref=f"catima-runtime:sha256:{expected_sha256};Z={z}")
        for z, rows in groups.items()
    }
    metadata = {k: v for k, v in raw.items() if k not in ("rows", "right_limits", "threshold_rechecks")}
    return CatimaHzeDataset(expected_sha256, MappingProxyType(tables), MappingProxyType(metadata))
