"""Analytic GL4 response checks; no archived response, orbit or native solver."""

from __future__ import annotations

from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from radar.core.spectra import ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.shielding import mission_gl4 as gl4
from radar.shielding import mission_grids
from radar.shielding.proton_al_secondary import PROTON_AL_SECONDARY_SCREENED_DOMAIN_REASON

EDGES = (1.0, 3.0, 7.0)
NODES = (1.0, 3.0, 5.0)
DEPTH = 1.0
PIN = "a" * 64


@pytest.fixture
def payload(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    # Keep the loader's response parsing, depth policy and fingerprint checks;
    # substitute only the externally pinned resource ids and energy axes.
    monkeypatch.setattr(gl4, "_SIZES", {"ap8": 3, "ap9": 3})
    monkeypatch.setattr(mission_grids, "proton_windows", lambda: {"ap8": EDGES, "ap9": EDGES})
    monkeypatch.setattr(
        gl4, "validate_normative_resource_integrity", lambda _: SimpleNamespace(sha256=PIN)
    )
    point = dict(
        counts=[[1, 4], [3, 2], [5, 1]],
        below=[1, 0, 0],
        outside=[0, 2, 0],
        cut150=[0, 0, 4],
        missing_mt3=[False, False, True],
    )
    box = dict(
        counts=[[2, 4], [1, 8]],
        below=[0, 0],
        outside=[0, 0],
        cut150=[0, 0],
        missing_mt3=[False, False],
    )
    return dict(
        schema=gl4.SCHEMA,
        resources=dict.fromkeys(gl4.RESOURCES, PIN),
        depth_steps=24,
        threshold_mev=150,
        normative_export_allowed=False,
        inputs={"ap8": EDGES, "ap9": NODES},
        outputs={"ap8": EDGES, "ap9": EDGES},
        jobs=[dict(depth=d, response={"ap8": box, "ap9": point}) for d in (0.01, 0.1, 1, 3, 10)],
    )


def _read(tmp_path: Path, raw: bytes, pin: str | None = None) -> gl4.MissionGL4:
    bundle = tmp_path / "response.json.gz"
    bundle.write_bytes(raw)
    return gl4.MissionGL4.load(bundle, pin or sha256(raw).hexdigest())


@pytest.fixture
def response(tmp_path: Path, payload: dict[str, Any]) -> gl4.MissionGL4:
    return _read(tmp_path, gzip.compress(json.dumps(payload).encode()))


def test_archived_ap9_last_cell_must_be_empty_to_split(
    tmp_path: Path, payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from radar.erb import irene
    from radar.shielding.proton_al import log_bin_edges_from_centers

    nodes = (1., 3., 4.)
    native = log_bin_edges_from_centers(nodes)
    monkeypatch.setattr(mission_grids, "proton_windows", lambda: {"ap8": EDGES, "ap9": native})
    payload["outputs"]["ap9"] = native
    monkeypatch.setattr(irene, "AP9_MEV", nodes)
    monkeypatch.setattr(mission_grids, "AP9_MEV", nodes)
    monkeypatch.setattr(gl4, "load_normative_proton_al_range_table", lambda: SimpleNamespace(
        range_at_energy=lambda e: 100. * e, energy_at_range=lambda r: r / 100.,
        range_g_cm2=(0., 500.),
    ))
    payload["inputs"]["ap9"] = nodes
    for job in payload["jobs"]:
        job["response"]["ap9"]["counts"] = [[1, 4, 1], [3, 2, 0], [5, 1, 0]]
    with pytest.raises(ValueError, match="cannot be split"):
        _read(tmp_path, gzip.compress(json.dumps(payload).encode()))
    for job in payload["jobs"]:
        for row in job["response"]["ap9"]["counts"]:
            row[-1] = 0
    updated = _read(tmp_path, gzip.compress(json.dumps(payload).encode()))
    assert updated.outputs["ap9"][-1] == 4.
    assert updated._response("ap9", 1.).counts.tolist() == [[1, 4, 0, 0], [3, 2, 0, 0], [5, 1, 0, 0]]


def _pair(*, cumulative: bool = False) -> tuple[Spectrum1D, Spectrum1D]:
    source = Spectrum1D(
        x=NODES,
        y=(2.0, 1.0, 3.0),
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE if cumulative else Unit.DIFFERENTIAL_FLUX,
        quantity=(
            SpectrumQuantity.DIFFERENTIAL_FLUENCE
            if cumulative
            else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
        ),
        particle=Particle.PROTON,
        source=RadiationSource.ERB,
        model="analytic",
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY,
        location=SpectrumLocation.ON_ORBIT,
        assessment_mode=AssessmentMode.CUMULATIVE if cumulative else AssessmentMode.PEAK,
        temporal_basis=TemporalBasis.MISSION_TOTAL if cumulative else TemporalBasis.SOURCE_MAXIMUM,
        mission_duration_s=50.0 if cumulative else None,
    )
    primary = replace(
        source,
        x=(2.0, 5.0),
        y=(101.0, 102.0),
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        bin_edges=EDGES,
        location=SpectrumLocation.BEHIND_SHIELD,
        shielding=ShieldingDescriptor("aluminium", DEPTH),
    )
    return source, primary


@pytest.mark.parametrize("cumulative", [False, True])
def test_counts_become_densities_on_exit_bins_without_time_scaling(
    response: gl4.MissionGL4, cumulative: bool
) -> None:
    source, primary = _pair(cumulative=cumulative)
    out = response.secondary(source, primary, DEPTH)
    # (2,1,3) @ counts = (20,13); exit widths are 2 and 4 MeV.
    assert out.y == (10.0, 3.25)
    assert (out.x, out.bin_edges, out.shielding) == (primary.x, EDGES, primary.shielding)
    assert out.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
    assert out.location is SpectrumLocation.BEHIND_SHIELD
    assert out.y_unit is source.y_unit and out.quantity is source.quantity
    assert out.mission_duration_s == source.mission_duration_s
    assert out.assessment_mode is source.assessment_mode
    assert out.completeness is SpectrumCompleteness.INCOMPLETE
    step = out.transformation_chain[-1]
    assert step.name == gl4.MODEL
    params = dict(step.parameters)
    assert params["gl4_sha256"] == response.fingerprint
    assert params["incident_bin_operator"] == "linear_point_samples"
    assert params["time_multiplier"] == "none"
    assert float(params["secondary_integral_above_threshold"]) == 12
    assert float(params["secondary_integral_below_window"]) == 2
    assert float(params["unrepresented_incident_integral"]) == 2


def test_ap8_uses_bin_edges_and_one_coefficient_per_bin(response: gl4.MissionGL4) -> None:
    source, primary = _pair()
    binned = replace(
        source,
        x=(1.5, 6.0),
        y=(2.0, 4.0),
        bin_edges=EDGES,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
    )
    out = response.secondary(binned, primary, DEPTH)
    assert out.y == (4.0, 10.0)
    assert (
        dict(out.transformation_chain[-1].parameters)["incident_bin_operator"]
        == "constant_on_ap8_bin"
    )
    with pytest.raises(ValueError):
        response.secondary(replace(binned, bin_edges=(1.0, 3.1, 7.0)), primary, DEPTH)


def test_superposition_and_domain_flags_only_for_contributing_rows(
    response: gl4.MissionGL4,
) -> None:
    source, primary = _pair()

    def fold(*values: float) -> Spectrum1D:
        return response.secondary(replace(source, y=values), primary, DEPTH)

    zero = fold(0, 0, 0)
    assert zero.y == (0.0, 0.0)
    assert zero.completeness is SpectrumCompleteness.INCOMPLETE
    rows = (fold(1, 0, 0), fold(0, 1, 0), fold(0, 0, 1))
    assert response.secondary(source, primary, DEPTH).y == tuple(
        2 * a + b + 3 * c for a, b, c in zip(*(s.y for s in rows), strict=True)
    )
    for i, out in enumerate((*rows, zero)):
        reasons = out.incomplete_reasons
        assert any("below the published" in r for r in reasons) == (i == 0)
        assert (PROTON_AL_SECONDARY_SCREENED_DOMAIN_REASON in reasons) == (i == 1)
        assert any("MT3 does not cover" in r for r in reasons) == (i == 2)


def test_mismatched_axes_shield_units_or_time_are_rejected(response: gl4.MissionGL4) -> None:
    incident, primary = _pair()
    fluence, total = _pair(cumulative=True)
    for source, output in (
        (replace(incident, x=(1.0, 3.01, 5.0)), primary),
        (incident, replace(primary, bin_edges=(1.0, 3.1, 7.0))),
        (incident, replace(primary, shielding=ShieldingDescriptor("aluminium", 0.1))),
        (replace(incident, x_unit=Unit.LET), primary),
        (incident, replace(primary, x_unit=Unit.LET)),
        (incident, replace(primary, y_unit=Unit.DIFFERENTIAL_FLUENCE)),
        (replace(incident, y_unit=Unit.INTEGRAL_FLUX), replace(primary, y_unit=Unit.INTEGRAL_FLUX)),
        (
            replace(incident, quantity=SpectrumQuantity.INTEGRAL_FLUX),
            replace(primary, quantity=SpectrumQuantity.INTEGRAL_FLUX),
        ),
        (incident, total),
        (fluence, replace(total, mission_duration_s=100.0)),
        (incident, replace(primary, temporal_basis=TemporalBasis.MISSION_TOTAL)),
    ):
        with pytest.raises(ValueError):
            response.secondary(source, output, DEPTH)


def test_loader_refuses_wrong_hash_and_truncated_stream(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    raw = gzip.compress(json.dumps(payload).encode())
    with pytest.raises(ValueError, match="SHA256"):
        _read(tmp_path, raw, "0" * 64)
    with pytest.raises(ValueError):
        _read(tmp_path, raw[:-5])


@pytest.mark.parametrize(
    "fault", ["shape", "negative", "nan", "flag", "axis", "window", "pin", "depth", "release"]
)
def test_correct_digest_does_not_authorize_invalid_data(
    tmp_path: Path, payload: dict[str, Any], fault: str
) -> None:
    point = payload["jobs"][-1]["response"]["ap9"]
    if fault == "shape":
        point["counts"].pop()
    elif fault == "negative":
        point["below"][0] = -1
    elif fault == "nan":
        point["outside"][0] = float("nan")
    elif fault == "flag":
        point["missing_mt3"][0] = 0
    elif fault == "axis":
        payload["inputs"]["ap9"] = [1, 3, 3]
    elif fault == "window":
        payload["outputs"]["ap8"] = [1, 4, 7]
    elif fault == "pin":
        payload["resources"][gl4.RESOURCES[0]] = "e" * 64
    elif fault == "depth":
        payload["jobs"][-1]["depth"] = 11
    elif fault == "release":
        payload["normative_export_allowed"] = True
    with pytest.raises(ValueError):
        _read(tmp_path, gzip.compress(json.dumps(payload).encode()))
