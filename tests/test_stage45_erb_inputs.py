"""Portable Step 4.5 roster: no RADBELT traces, IRENE jobs or private files."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from math import pi, sqrt
from pathlib import Path

import pytest

from radar.core.constants import DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV
from radar.core.types import AssessmentMode
from radar.erb import mcilwain
from radar.erb.irene import AE9_MEV, AP9_MEV, IreneMissionErbModel
from radar.validation import source_grid_matrix as matrix
from radar.validation.stage4_spectra import build_stage4_reference_config
from scripts import stage45_erb_inputs as erb
from scripts import stage45_sources as sources
from scripts.check_ae8_transport import PROFILE
from scripts.check_erb_sampling import SCENARIOS
from scripts.stage4_secondary_batch_inputs import VERSIONS
from scripts.stage4_secondary_batch_operator import Row, digest
from test_secondary_mission45 import _case


def _spectra(grid: str) -> tuple[Row, Row]:
    bins: Row = {}
    points: Row = {}
    for particle, edges, xs in (
        ("proton", mcilwain._PROTON_EDGES, AP9_MEV),
        ("electron", mcilwain._ELECTRON_EDGES, AE9_MEV),
    ):
        for kind, density, unit in (
            ("maximum_flux", 2.0, "cm^-2 s^-1 MeV^-1"),
            ("mission_fluence", 3.0, "cm^-2 MeV^-1"),
        ):
            key = f"{particle} {kind}"
            bins[key] = dict(
                x=[sqrt(a * b) for a, b in zip(edges, edges[1:])],
                edges=list(edges),
                y=[density] * (len(edges) - 1),
                unit=unit,
                integral=density * (edges[-1] - edges[0]),
                sampling=dict(
                    particle=particle,
                    product_kind=kind,
                    angular_basis="omnidirectional_4pi",
                    radbelt_grid=grid,
                    radbelt_peak_rounds="9",
                ),
            )
            points[key] = dict(
                x=list(xs), unit=unit, y=[density] * len(xs), integral=density * (xs[-1] - xs[0])
            )
    return bins, points


@pytest.fixture
def reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    def save(name: str, *, canonical: bool = False, **fields: object) -> str:
        contents = dict(status="INCOMPLETE", normative_export_allowed=False, **fields)
        raw = json.dumps(contents, indent=2).encode()
        (tmp_path / name).write_bytes(raw)
        return sha256(
            json.dumps(contents, sort_keys=True).encode() if canonical else raw
        ).hexdigest()

    cases, runs = [], {}
    for orbit, scenario in SCENARIOS.items():
        cfg = build_stage4_reference_config(scenario, AssessmentMode.PEAK, profile=PROFILE)
        common = dict(orbit=asdict(cfg.orbit), mission=asdict(cfg.mission))
        bins, points = _spectra("96x72" if orbit == "GEO" else "384x288")
        case = dict(
            **common,
            profile=PROFILE.value,
            version=mcilwain.McIlwainAe8Ap8ErbModel.version,
            kp=3,
            runs={"double": {"spectra": bins}},
        )
        pin = save(
            f"ae8_audit_1226_v2_{orbit}.json",
            schema="radar.stage4.engineering_erb_sampling.v1",
            cases={orbit: case},
        )
        cases.append(orbit + ":" + pin)
        runs[orbit + "2"] = save(
            f"irene_43_{orbit}_2_v3.json",
            canonical=True,
            **common,
            scale=2,
            model=IreneMissionErbModel.version,
            spectra=points,
            layers={"0": points},
            metadata=dict(
                irene_window="full_mission",
                irene_window_seconds="157788000",
                irene_quadrature_weight_sum_s="157788000",
            ),
            mission_peaks={p: dict(offset_s=0.5) for p in ("proton", "electron")},
        )
    monkeypatch.setattr(
        erb, "AP8_INDEX", save("ae8_al_audit_1226_v2.json", cases=dict.fromkeys(cases))
    )
    monkeypatch.setattr(erb, "AP9_INDEX", save("irene_43_matrix_v3.json", runs=runs))
    return tmp_path


def test_native_bins_and_point_values_preserved(reports: Path) -> None:
    rows = erb.load_rows(reports)
    assert len(rows) == 12
    for r in rows:
        assert r["time_factor"] == "none" and r["level"] == 1
        assert r["xy_sha256"] == digest((r["x"], r["y"]))
        assert set(r["y"]) == {2.0 if r["mode"] == "peak" else 3.0}
        if r["source"] == "ap8":
            assert r["ordinate_basis"] == "bin_average"
            assert r["edges_mev"] == mcilwain._PROTON_EDGES
            assert r["x"][0] > r["edges_mev"][0] and r["x"][-1] < r["edges_mev"][-1]
        else:
            assert r["ordinate_basis"] == "point_sample"
            assert r["edges_mev"] is None and r["x"] == AP9_MEV


@pytest.mark.parametrize("filename", ["ae8_audit_1226_v2_HEO.json", "irene_43_GEO_2_v3.json"])
def test_reject_modified_archives(reports: Path, filename: str) -> None:
    (reports / filename).write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        erb.load_rows(reports)


def test_reject_short_mission_and_missing_ap8_upper_edge(reports: Path) -> None:
    runs = erb.refined_runs(reports)
    ap8, ap9 = runs["ap8", "HEO"], runs["ap9", "HEO"]
    ap8["spectra"]["proton maximum_flux"]["edges"].pop()
    with pytest.raises(ValueError, match="native bins"):
        erb._radbelt(ap8, "384x288")
    ap9["metadata"]["irene_window_seconds"] = "86400"
    with pytest.raises(ValueError, match="five-year"):
        erb._irene(ap9, "HEO")


def _add_sep(level: Row) -> None:
    """Use the existing synthetic mission fixture, changing source and peak convention."""
    xs = matrix.refine_grid(DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV, level["level"])
    for rec in deepcopy(level["on_orbit_sources"]):
        raw = rec["product"]
        spectrum = raw["spectrum"]
        peak = spectrum["assessment_mode"] == "peak"
        rec["key"] = rec["key"].replace("gcr:", "sep:")
        spectrum.update(source="sep", x=list(xs), y=[spectrum["y"][0]] * len(xs))
        spectrum["model_reference"]["version"] = VERSIONS["sep"]
        step = dict(
            name="sep_normative_source_spectrum",
            version=VERSIONS["sep"],
            parameters=[
                ["coefficient_model", "ost_134_1044_2007"],
                ["table_product", "peak_flux" if peak else "fluence"],
                ["exceedance_probability", "0.1"],
            ],
        )
        access = spectrum["transformation_chain"][-1]
        # The GCR template uses monthly access. SEP has a fixed mission
        # source and must carry its own operator trace, even on the same orbit.
        access["parameters"] = [
            pair for pair in access["parameters"] if not pair[0].startswith("operator_")
        ] + [
            [f"operator_{k}", v] for k, v in level["orbit_operators"]["sep"]["parameters"]
        ]
        chain = [step]
        if peak:
            raw["kind"] = "peak_flux"
            spectrum.update(quantity="peak_differential_flux", temporal_basis="sep_peak")
            chain.append(
                dict(
                    name="directional_to_omnidirectional_4pi",
                    version="1",
                    parameters=[["solid_angle_sr", str(4 * pi)]],
                )
            )
            for pair in access["parameters"]:
                if pair[0] == "source_statistic_application":
                    pair[1] = "source_peak_not_instantaneous_orbit_maximum"
        spectrum["transformation_chain"] = [*chain, access]
        rec["integral"] = (xs[-1] - xs[0]) * spectrum["y"][0]
        level["on_orbit_sources"].append(rec)


def test_complete_roster_and_strict_sep_provenance(
    reports: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, pins = _case(guards=True)
    for case in data["scenarios"]:
        for lv in case["levels"][1:]:
            _add_sep(lv)
    monkeypatch.setattr(matrix, "_pins", lambda: pins)
    monkeypatch.setattr("radar.validation.proton_grid_sources._read_report", lambda *args: data)
    rows = sources.load_rows(reports)
    assert len(rows) == 36
    assert {r["nodes"] for r in rows if r["source"] == "sep"} == {165, 329}
    assert {r["source"] for r in rows} == {"gcr", "sep", "ap8", "ap9"}

    level = data["scenarios"][0]["levels"][1]
    operator = level["orbit_operators"]["sep"]
    (record,) = (r for r in level["on_orbit_sources"] if r["key"] == "sep:peak:1")
    with pytest.raises(ValueError, match="operator"):
        sources._sep(record, AssessmentMode.PEAK, 2, dict(operator, model_version="old"))
    with pytest.raises(ValueError, match="integral"):
        sources._sep(dict(record, integral_unit="cm^-2"), AssessmentMode.PEAK, 2, operator)
    record["product"]["spectrum"]["transformation_chain"][1]["parameters"][0][1] = "1"
    with pytest.raises(ValueError, match="angular"):
        sources.load_rows(reports)
