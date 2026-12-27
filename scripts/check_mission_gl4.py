"""Replay the 4.5 direct GL4 jobs against the 4.6 offline folding operator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, SpectrumCompleteness
from radar.shielding.mission_gl4 import MissionGL4
from radar.shielding.proton_al_secondary import combine_primary_and_secondary_proton_spectra
from radar.shielding.proton_let_diagnostic import calculate_proton_let_diagnostic
from radar.shielding.resources import load_normative_shielding_tables
from radar.validation import proton_grid_sources as saved
from scripts import check_stage45_identity as primary
from scripts.stage4_secondary_batch_operator import SHIELDS, Row, digest

BUNDLE = "77e6843eadbb4c5914f1402519e17a77f10f9d98e0cdd033245fb7d970753e56"
CHECKS = "767b0a8890fc2e879bf46de41c9c1b2254ac1251d51c83177e6c9685a3ad8669"
REL_TOL = 2e-12


@dataclass
class Comparison:
    positive: int = 0
    both_zero: int = 0
    max_relative: float = 0.0
    worst: str | None = None

    def add(self, actual: float, reference: float, case: str) -> None:
        if not all(isfinite(x) and x >= 0 for x in (actual, reference)):
            raise ValueError(f"{case}: invalid count")
        if actual == reference == 0:
            self.both_zero += 1
            return
        if not actual or not reference:
            raise ValueError(f"{case}: zero mismatch {actual} vs {reference}")
        self.positive += 1
        delta = abs(actual - reference) / reference
        if delta > self.max_relative:
            self.max_relative = delta
            self.worst = case
        if delta > REL_TOL:
            raise ValueError(f"{case}: {actual} vs {reference}, relative error {delta}")


def _read(path: Path, expected: str) -> Row:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong reference file: {path}")
    document: Row = json.loads(data)
    return document


def _inputs(folder: Path) -> dict[primary.Key, Spectrum1D]:
    # Replay frozen spectra, not the current release's upstream generators.
    archive = saved._read_report(
        folder / "s45_v3_guards.json.gz",
        primary.MATRIX,
        saved.MAX_COMPRESSED_BYTES,
        saved.MAX_DECODED_BYTES,
    )
    inputs = {k: s for k, s in primary._belts().items() if s.particle is Particle.PROTON}
    for scenario in archive["scenarios"]:
        for state in scenario["levels"]:
            level = state["level"]
            if level not in (2, 4):
                continue
            for entry in state["on_orbit_sources"]:
                raw = entry["product"]["spectrum"]
                if raw["particle"] != "proton":
                    continue
                s = saved.spectrum_from_json(raw)
                if s.assessment_mode is None:
                    raise ValueError("Missing mode")
                key = s.source.value, scenario["scenario"], s.assessment_mode.value, level
                if key in inputs:
                    raise ValueError(f"Duplicate source: {key}")
                inputs[key] = s
    expected = {
        (src, orbit, mode, level)
        for src in ("ap8", "ap9", "gcr", "sep")
        for orbit in ("LEO", "GEO", "HEO")
        for mode in ("peak", "cumulative")
        for level in ((1,) if src.startswith("ap") else (2, 4))
    }
    if inputs.keys() != expected:
        raise ValueError("Missing 4.5 source or unexpected grid")
    return inputs


def _key(r: Row) -> primary.Key:
    return r["source"], r["orbit"], r["mode"], r["level"]


def check(folder: Path) -> Row:
    gl4 = MissionGL4.load(folder / "s46_mission_gl4.json.gz", BUNDLE)
    checks = _read(folder / "s45_all_checks.json", CHECKS)
    inputs = _inputs(folder)
    tables = load_normative_shielding_tables(include_hze=False)
    baseline = [r for r in checks["combined"] if r["run"] == "base"]
    totals = {(r["shield_g_cm2"], _key(r)): r for r in baseline}
    if len(totals) != 180 or len(baseline) != 180:
        raise ValueError("Expected 180 unique 4.5 reference spectra")
    metrics = {
        k: Comparison()
        for k in (
            "secondary_channels",
            "secondary_integral",
            "total_channels",
            "total_integral",
            "below_window",
            "threshold150",
            "outside",
            "let_integral",
            "let_omitted",
        )
    }
    for d in SHIELDS[1:]:
        name = f"{d:g}_base.json"
        job = _read(folder / "s45_all_mission" / name, checks["files"][name]["sha256"])["job"]
        edges = tuple(job["edges_mev"])
        if (
            job["shield_g_cm2"] != d
            or len(job["rows"]) != len(inputs)
            or {_key(r) for r in job["rows"]} != inputs.keys()
        ):
            raise ValueError(f"Unpaired job: {name}")
        for r in job["rows"]:
            key = _key(r)
            case = f"{key} Al={d:g}"
            s = inputs[key]
            ref = totals.pop((d, key))
            if (
                digest((s.x, s.y)) != r["xy_sha256"]
                or r["unit"] != ("cm^-2" if key[2] == "cumulative" else "cm^-2 s^-1")
                or ref["unit"] != r["unit"]
                or len(r["counts"]) != len(edges) - 1
            ):
                raise ValueError(f"{case}: inconsistent reference")
            survived = primary._positive(s, d, tables)[1]
            sec = gl4.secondary(s, survived, d)
            primary._metadata(s, sec, d)
            total = combine_primary_and_secondary_proton_spectra(primary=survived, secondary=sec)
            native = tuple(job["domains"][key[0]])
            for spec in (sec, total):
                if (
                    spec.bin_edges != native
                    or spec.x != survived.x
                    or spec.completeness != SpectrumCompleteness.INCOMPLETE
                ):
                    raise ValueError(f"{case}: window or qualification changed")
            # Compare channel counts, not interpolated differential densities.
            indices = [edges.index(x) for x in native]
            projected = [fsum(r["counts"][a:b]) for a, b in zip(indices, indices[1:])]
            for i, (y, z, p, q) in enumerate(
                zip(sec.y, total.y, projected, ref["counts"], strict=True)
            ):
                width = native[i + 1] - native[i]
                metrics["secondary_channels"].add(y * width, p, f"{case} bin={i}")
                metrics["total_channels"].add(z * width, q, f"{case} bin={i}")
            metrics["secondary_integral"].add(sec.integral_conserved(), r["integral"], case)
            metrics["total_integral"].add(total.integral_conserved(), ref["integral"], case)
            params = dict(sec.transformation_chain[-1].parameters)
            for metric, field, target in (
                ("below_window", "secondary_integral_below_window", r["below_window"]),
                ("threshold150", "secondary_integral_above_threshold", r["threshold150"]),
                (
                    "outside",
                    "unrepresented_incident_integral",
                    r["outside_panel_range_domain"]
                    + r["entire_panel_path_outside_reaction_support"],
                ),
            ):
                metrics[metric].add(float(params[field]), target, case)
            let = calculate_proton_let_diagnostic(total, tables.proton_si_let)
            if let.spectrum is None or let.omitted_energy_integral is None:
                raise ValueError(f"{case}: missing LET diagnostic")
            metrics["let_integral"].add(let.spectrum.integral_conserved(), ref["let"], case)
            metrics["let_omitted"].add(let.omitted_energy_integral, ref["omitted"], case)
    if totals:
        raise ValueError("Missing cases")
    return dict(
        bundle_sha256=BUNDLE,
        checks_sha256=CHECKS,
        matrix_sha256=primary.MATRIX,
        cases=len(baseline),
        relative_tolerance=REL_TOL,
        physical_accuracy_verified=False,
        normative_export_allowed=False,
        metrics={k: asdict(v) for k, v in metrics.items()},
    )


if __name__ == "__main__":
    print(json.dumps(check(Path("outputs/validation")), indent=2, allow_nan=False))
