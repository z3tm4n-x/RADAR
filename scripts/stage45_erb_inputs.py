"""Replay the accepted Step 4.3 refined RADBELT and full-mission IRENE spectra."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

from radar.core.types import AssessmentMode
from radar.core.units import Unit
from radar.erb import mcilwain
from radar.erb.irene import IreneMissionErbModel
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts.check_ae8_transport import PROFILE
from scripts.check_erb_sampling import SCENARIOS
from scripts.check_irene_mean_al import SECONDS, _sources
from scripts.stage4_secondary_batch_operator import Row, digest

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
# The pinned 4.3 archive predates adaptive longitude and contour sampling.
ARCHIVE_MAP_VERSION = "ae8_ap8_radbelt_mcilwain_v5"
AP8_INDEX = "3d622ec780bc27d878d41bfbcd8942a23beccd373b0a0b0c64c42aae423f6d3e"
AP9_INDEX = "b5a65598359aacc2244e353f2b2002bbf37d3d5b766a467c7dddf783f8df69f8"
ORBITS = ("LEO", "GEO", "HEO")
PRODUCTS = {"peak": "maximum_flux", "cumulative": "mission_fluence"}


def _read(path: Path, expected: str, *, canonical: bool = False) -> Row:
    raw = path.read_bytes()
    # The IRENE matrix signs the decoded JSON, not its indentation or newlines.
    if canonical:
        raw = json.dumps(json.loads(raw), sort_keys=True, allow_nan=False).encode()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name}: Step 4.3 SHA-256 mismatch.")
    data: Row = json.loads(raw)
    if data["normative_export_allowed"] is not False or data["status"] != "INCOMPLETE":
        raise ValueError(f"{path.name}: unexpected qualification.")
    return data


def _radbelt(run: Row, grid: str) -> None:
    for particle, edges in (
        ("proton", mcilwain._PROTON_EDGES),
        ("electron", mcilwain._ELECTRON_EDGES),
    ):
        centers = tuple(sqrt(a * b) for a, b in zip(edges, edges[1:]))
        for mode, kind in PRODUCTS.items():
            spec = run["spectra"][f"{particle} {kind}"]
            info = spec["sampling"]
            unit = Unit.DIFFERENTIAL_FLUX if mode == "peak" else Unit.DIFFERENTIAL_FLUENCE
            ys = spec["y"]
            if (
                info["particle"] != particle
                or info["product_kind"] != kind
                or info["angular_basis"] != "omnidirectional_4pi"
                or info["radbelt_grid"] != grid
                or (mode == "peak" and info["radbelt_peak_rounds"] != "9")
                or spec["unit"] != unit.value
                or tuple(spec["x"]) != centers
                or tuple(spec["edges"]) != edges
                or len(ys) != len(centers)
                or not all(isfinite(y) and y >= 0 for y in ys)
            ):
                raise ValueError(f"Invalid RADBELT native bins: {particle}/{mode}.")
            value = fsum((b - a) * y for a, b, y in zip(edges[:-1], edges[1:], ys, strict=True))
            if not isclose(value, spec["integral"], rel_tol=1e-13):
                raise ValueError("Inconsistent RADBELT bin integral.")


def _irene(run: Row, orbit: str) -> None:
    meta = run["metadata"]
    if (
        run["model"] != IreneMissionErbModel.version
        or run["scale"] != 2
        or meta["irene_window"] != "full_mission"
        or float(meta["irene_window_seconds"]) != SECONDS
        or not isclose(
            float(meta["irene_quadrature_weight_sum_s"]), SECONDS, rel_tol=0, abs_tol=1e-7
        )
    ):
        raise ValueError("Expected the refined five-year IRENE Mean mission.")
    # Existing reader validates native point grids, units and integral conservation.
    for label, source in _sources(orbit, run["spectra"]).items():
        spec = run["spectra"][label]
        if (
            run["layers"]["0"][label] != spec
            or not all(isfinite(y) and y >= 0 for y in source.y)
            or run["mission_peaks"][label.split()[0]]["offset_s"] != 0.5
        ):
            raise ValueError("IRENE mission peak probes or incident spectrum changed.")


def refined_runs(folder: Path = OUTPUTS) -> dict[tuple[str, str], Row]:
    """Return original run records for both particle species, matched to Step 4.3."""
    ap8 = _read(folder / "ae8_al_audit_1226_v2.json", AP8_INDEX)
    ap9 = _read(folder / "irene_43_matrix_v3.json", AP9_INDEX)
    keys = dict(key.split(":", 1) for key in ap8["cases"])
    result: dict[tuple[str, str], Row] = {}
    for orbit in ORBITS:
        cfg = build_stage4_reference_config(SCENARIOS[orbit], AssessmentMode.PEAK, profile=PROFILE)
        old = _read(folder / f"ae8_audit_1226_v2_{orbit}.json", keys[orbit])
        case = old["cases"][orbit]
        run = case["runs"]["double"]
        current = _read(
            folder / f"irene_43_{orbit}_2_v3.json", ap9["runs"][orbit + "2"], canonical=True
        )
        if (
            old["schema"] != "radar.stage4.engineering_erb_sampling.v1"
            or case["version"] != ARCHIVE_MAP_VERSION
            or case["profile"] != PROFILE.value
            or case["kp"] != cfg.kp
            or case["orbit"] != current["orbit"]
            or current["orbit"] != asdict(cfg.orbit)
            or case["mission"] != current["mission"]
            or current["mission"] != asdict(cfg.mission)
        ):
            raise ValueError(f"{orbit}: incompatible Step 4.3 configuration.")
        m, n = mcilwain.engineering_grid(cfg.orbit)
        _radbelt(run, f"{2 * m}x{2 * n}")
        _irene(current, orbit)
        result["ap8", orbit] = run
        result["ap9", orbit] = current
    return result


def load_rows(folder: Path = OUTPUTS) -> list[Row]:
    """Do not interpolate the AP8 centers: the 35 values are native bin averages."""
    rows = []
    for (model, orbit), run in refined_runs(folder).items():
        binned = model == "ap8"
        for mode, kind in PRODUCTS.items():
            spec = run["spectra"][f"proton {kind}"]
            x, y = tuple(spec["x"]), tuple(spec["y"])
            edges = tuple(spec["edges"]) if binned else None
            rows.append(
                dict(
                    source=model,
                    orbit=orbit,
                    mode=mode,
                    level=1,
                    x=x,
                    y=y,
                    nodes=len(x),
                    edges_mev=edges,
                    ordinate_basis="bin_average" if binned else "point_sample",
                    xy_sha256=digest((x, y)),
                    incident_unit=spec["unit"],
                    time_factor="none",
                    version=ARCHIVE_MAP_VERSION if binned else run["model"],
                    provenance=dict(
                        index_sha256=AP8_INDEX if binned else AP9_INDEX,
                        sampling="double" if binned else "scale=2",
                        mission_seconds=SECONDS,
                        status="INCOMPLETE",
                    ),
                )
            )
    return rows
