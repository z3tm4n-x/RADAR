"""Spectral comparison invariants; no copies of the user's K tables required."""

from dataclasses import asdict
from hashlib import sha256
import json
from math import log
from pathlib import Path
from typing import Any

import pytest

from scripts import check_ost_k46 as k
from scripts import extract_ost_k46 as pdf
from scripts import run_k_ae8 as belts
from scripts import run_k_sep as sep
from scripts.extract_ost_k46 import COLUMNS


def test_integral_intersects_native_intervals_and_integrates_log_case() -> None:
    assert k.integral([1, 2, 4], [4, 2, 1], 1.5, 3, power=True) == pytest.approx(4 * log(2))
    assert k.integral([1, 2, 4], [1, 4, 16], 1, 3, power=True) == pytest.approx(26 / 3)
    assert k.integral([1, 2, 4], [1, 4, 16], 1, 3) == pytest.approx(9.5)
    assert k.integral([1, 2, 3], [0, 4, 0], 1.5, 3, power=True) == pytest.approx(3.5)


@pytest.mark.parametrize(
    "x,y",
    [
        ([], []),
        ([1, 2], [1]),
        ([1, 2], [1, -2]),
        ([1, 2], [float("nan"), 1]),
        ([1, 1, 2], [1, 2, 3]),
        ([1.5, 2], [2, 1]),
        ([1, 1.5], [2, 1]),
    ],
)
def test_bad_support_is_not_silently_extrapolated(x: list[float], y: list[float]) -> None:
    with pytest.raises(ValueError):
        k.integral(x, y, 1, 2)


def test_native_bins_overlap_and_missing_weight() -> None:
    b = dict(
        edges_mev=[1, 2, 5],
        fluence=[2, 4],
        unavailable_bins=[],
        min=dict(fluence=[1, 0], unavailable_bins=[1]),
    )
    assert k.bin_integral(b, 1.5, 4) == 9
    assert k.bin_integral(b, 1, 2, "min") == 1
    assert k.bin_integral(b, 1, 2.01, "min") is None
    with pytest.raises(ValueError):
        k.bin_integral(b, 1, 6)
    with pytest.raises(ValueError):
        k.bin_integral(dict(b, fluence=[2, -1]), 1, 5)
    assert k.ratio(None, 1) is None
    assert k.ratio(0, 0) is None
    assert k.ratio(1, 0) is None
    assert k.ratio(0, 1) == 0


def test_shape_comparison_does_not_certify_normalization() -> None:
    assert k.shape_error([2, 4], [1, 2]) == 0
    assert k.shape_error([2, 5], [1, 2]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        k.shape_error([1, 2], [0, 1])


def test_source_screen_is_not_a_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_extract(path: Path, *, all_sep: bool = False) -> dict[str, Any]:
        if not all_sep:
            return {}
        return {"spectra": {"K.3.4": {"1": {"x": [1, 2, 3], "y": [2, 101, 102]}}}}

    monkeypatch.setattr(pdf, "extract", fake_extract)
    report = tmp_path / "demo.json"
    solar = dict(x=[1, 2, 3], upper={"0.1": [2, 100, 100], "0.01": [3, 104, 104]})
    payload = dict(reference=sha256(b"{}").hexdigest(), solar=solar)
    report.write_text(json.dumps(payload), encoding="utf-8")
    assert pdf.screen(tmp_path, report)["abovemax_mev"]["K.3.4"]["1"] == {"0.1": [3], "0.01": []}
    report.write_text(json.dumps(dict(payload, reference="changed")), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        pdf.screen(tmp_path, report)


def test_solar_and_belt_geometries_are_distinct() -> None:
    assert sum(row[-1] for cases in COLUMNS.values() for row in cases.values()) == 432
    assert set(COLUMNS["sep"]) == set(sep.ORBITS)
    assert belts.ORBITS["LEO"].inclination_deg == 60
    assert [sep.ORBITS[s].inclination_deg for s in ("LEO51", "LEO98")] == [51.6, 98]
    assert [sep.ORBITS[s].argument_of_perigee_deg for s in ("HEO", "HEO45", "HEO90")] == [0, 45, 90]
    assert sep.ORBITS["HEO"] == belts.ORBITS["HEO"]
    assert sep.ORBITS["GEO"].perigee_altitude_km == 36000


def test_mixed_mission_cannot_enter_belt_comparison() -> None:
    common = dict(
        duration_s=315576000, mission=asdict(belts.MISSION), angular_basis="omnidirectional_4pi"
    )
    eight = dict(
        common,
        schema="radar.k46.ae8.v1",
        location="on_orbit",
        ordinate_basis="bin_average",
        fluence_unit="cm^-2 MeV^-1",
        cases={"LEO": {"orbit": asdict(belts.ORBITS["LEO"])}},
    )
    nine = dict(
        common,
        schema="radar.k46.irene_mean.turn_sample.v1",
        sample_turns=[32, 64],
        x_unit="MeV",
        y_unit=eight["fluence_unit"],
        orbits={"LEO": {"orbit": asdict(sep.ORBITS["LEO51"])}},
    )
    with pytest.raises(ValueError, match="geometry"):
        k.belts(eight, nine, {})
    with pytest.raises(ValueError, match="Different"):
        k.belts(eight, dict(nine, y_unit="cm^-2 MeV^-1 s^-1"), {})


def test_reference_must_match_local_verified_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sep, "ROOT", tmp_path)
    (tmp_path / "k46_ost.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Unexpected OST"):
        sep.load_k()
