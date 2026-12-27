"""Authenticated orbital proton spectra for the OST secondary-proton matrix.

Do not use the historical v3 GCR/v1 ERB outputs. The two event-aware source
levels are independent evaluations; only the unchanged native ERB energy
table is intentionally shared between levels. levels() replays the pinned v3
archive. --rebuild-erb emits v4 inputs for a separate, not yet pinned matrix.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode
from radar.erb.model import ErbModelInput, OstErbModel
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.pipelines.execution import build_pipeline_source_models
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.proton_grid_sources import spectrum_from_json
from radar.validation.stage4_spectra import STAGE4_REFERENCE_SCENARIOS, build_stage4_reference_config

BASE = Path(__file__).resolve().parents[1]
MATRIX = BASE / "outputs/validation/stage4_v4_event_grid4_20261202.json.gz"
MATRIX_SHA = "0ee218ee05f423abdf5710991ab4cf5b47d330dfa87d006f6d2d31f2f34dfd6a"
ERB = BASE / "outputs/validation/secondary_erb_inputs_v3_20261203.json"
ERB_SHA = "2f29e889921bc68838cea9d06c8a02a3bc8188715947f432e069c253734283af"
VERSIONS = {"gcr": "ost_134_1044_2007_change_2_appendix_v_v4",
            "sep": "ost_134_1044_2007_change_2_appendix_b_v1", "erb": "ost_appendix_a_v3"}
CURRENT_ERB = "ost_appendix_a_v4"
ORBITS = ("LEO", "GEO", "HEO")
Key = tuple[str, str, str]
Matrix = dict[Key, Spectrum1D]


def expected_kind(src: str, mode: str) -> str:
    if src not in VERSIONS or mode not in ("peak", "cumulative"):
        raise ValueError("Unrecognised source or mode.")
    if mode == "cumulative":
        return "mission_fluence"
    return "peak_flux" if src == "sep" else "maximum_flux"


def validate(
    s: Spectrum1D, src: str, mode: str, kind: str, *, rebuild_erb: bool = False,
    current_gcr: bool = False,
) -> None:
    """Keep the pinned v4 replay separate from the current mission matrix."""
    version = CURRENT_ERB if rebuild_erb and src == "erb" else VERSIONS.get(src)
    if current_gcr:
        if src != "gcr" or rebuild_erb:
            raise ValueError("Current GCR validation requires a GCR source.")
        version = OST_GCR_SOURCE_VERSION
    cumulative = mode == "cumulative"
    if (kind != expected_kind(src, mode) or s.assessment_mode != mode or s.source != src
            or s.particle != "proton" or s.species is None or s.species.atomic_number != 1
            or s.species.mass_number != 1 or s.location != "on_orbit" or s.shielding is not None
            or s.ordinate_basis != "point_sample" or s.bin_edges is not None
            or s.angular_basis != "omnidirectional_4pi" or s.axis_kind != "kinetic_energy"
            or s.x_unit != "MeV" or s.y_unit != ("cm^-2 MeV^-1" if cumulative else "cm^-2 s^-1 MeV^-1")
            or s.mission_duration_s != (157788000. if cumulative else None)
            or s.temporal_basis != ("mission_total" if cumulative else "sep_peak" if src == "sep" else "source_maximum")
            or s.quantity != ("differential_fluence" if cumulative else
                              "peak_differential_flux" if src == "sep" else "maximum_differential_flux")
            or s.model_reference is None or s.model_reference.version != version
            or len(s.x) < 2 or not all(isfinite(x) and x > 0 for x in s.x)
            or not all(b > a for a, b in zip(s.x, s.x[1:]))
            or not all(isfinite(y) and y >= 0 for y in s.y)):
        raise ValueError(f"Unexpected {src}/{mode} finite orbital proton source.")


def _erb_orbit(name: str) -> dict[str, Any]:
    orbit, = (s for s in STAGE4_REFERENCE_SCENARIOS if s.name == name)
    cfg = build_stage4_reference_config(orbit, AssessmentMode.PEAK)
    model = build_pipeline_source_models(cfg).erb_model
    if (not isinstance(model, OstErbModel) or model.version != CURRENT_ERB
            or model.peak_state != "worst" or (model.anomaly_samples, model.node_samples) != (48, 36)):
        raise ValueError("OST ERB native orbit sampling or peak selection changed.")
    calc = model.calculate(ErbModelInput(cfg, build_calculation_solar_activity(cfg)))
    result: dict[str, Any] = {}
    for mode in ("peak", "cumulative"):
        p, = (p for p in calc.products if p.kind == expected_kind("erb", mode)
              and p.spectrum.particle == "proton")
        validate(p.spectrum, "erb", mode, p.kind, rebuild_erb=True)
        result[mode] = asdict(p.spectrum)
    return {"scenario": name, "config": asdict(cfg), "method_metadata": dict(calc.method_metadata),
            "spectra": result}


def rebuild_erb(path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_erb_orbit, ORBITS))
    out = {"schema": "radar.stage4.secondary.erb_inputs.v1",
           "origin": "build_pipeline_source_models(OST).erb_model.calculate; no transport",
           "status": "INCOMPLETE", "normative_export_allowed": False, "scenarios": rows}
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _pinned(path: Path, expected: str) -> dict[str, Any]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unmatched source SHA-256: {path.name}")
    obj: dict[str, Any] = json.loads(gzip.decompress(raw) if expected == MATRIX_SHA else raw)
    return obj


def _same_reference(name: str, cfg: dict[str, Any]) -> None:
    s, = (s for s in STAGE4_REFERENCE_SCENARIOS if s.name == name)
    # Match JSON arrays to their canonical tuple representation in the model.
    if cfg != json.loads(json.dumps(asdict(build_stage4_reference_config(s, AssessmentMode.PEAK)))):
        raise ValueError(f"Different profile/orbit/mission for {name}.")


def levels(matrix_path: Path = MATRIX, erb_path: Path = ERB) -> dict[int, Matrix]:
    """Two independent GCR/SEP levels, with the six fixed native ERB products."""
    data = _pinned(matrix_path, MATRIX_SHA)
    if (data["schema_version"] != "radar.stage4.source-grid-matrix.v1"
            or data["gcr_lag_boundary_grid"] is not True or data["time_multiplier"] != "none"
            or data["preflight"]["levels"] != [1, 2, 4] or data["normative_export_allowed"] is not False):
        raise ValueError("Unexpected event-aware OST-v4 calculation.")
    erb = _pinned(erb_path, ERB_SHA)
    if (erb["schema"] != "radar.stage4.secondary.erb_inputs.v1"
            or erb["normative_export_allowed"] is not False):
        raise ValueError("Not the diagnostic native ERB archive.")
    out: dict[int, Matrix] = {2: {}, 4: {}}
    for orbit in ORBITS:
        c, = (r for r in data["scenarios"] if r["scenario"] == orbit)
        b, = (r for r in erb["scenarios"] if r["scenario"] == orbit)
        _same_reference(orbit, c["config"])
        _same_reference(orbit, b["config"])
        for mode in ("peak", "cumulative"):
            erbs = spectrum_from_json(b["spectra"][mode])
            validate(erbs, "erb", mode, expected_kind("erb", mode))
            for n, mapping in out.items():
                mapping[orbit, "erb", mode] = erbs
                level, = (r for r in c["levels"] if r["level"] == n)
                for src in ("gcr", "sep"):
                    raw, = (p for p in level["on_orbit_sources"] if p["key"] == f"{src}:{mode}:1")
                    s = spectrum_from_json(raw["product"]["spectrum"])
                    validate(s, src, mode, raw["product"]["kind"])
                    nodes = {"gcr": {2: 449, 4: 609}, "sep": {2: 165, 4: 329}}[src][n]
                    unit = "cm^-2 s^-1" if mode == "peak" else "cm^-2"
                    if (len(s.x) != nodes or raw["integral_unit"] != unit
                            or not isclose(s.integral_conserved(), raw["integral"], rel_tol=2e-13)):
                        raise ValueError("Corrupt source ledger.")
                    mapping[orbit, src, mode] = s
    for key, fine in out[4].items():
        coarse = out[2][key]
        if (coarse.x[0] != fine.x[0] or coarse.x[-1] != fine.x[-1]
                or not set(coarse.x).issubset(fine.x)):
            raise ValueError("Source levels are not nested on identical finite support.")
    return out


def sources(level: int = 4) -> Matrix:
    if type(level) is not int or level not in (2, 4):
        raise ValueError("Choose source level 2 or 4.")
    return levels()[level]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-erb", type=Path, required=True, help="Exclusive new output file")
    rebuild_erb(parser.parse_args().rebuild_erb)
