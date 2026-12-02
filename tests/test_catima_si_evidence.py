"""Portable checks of the CATIMA/Si evidence summary, without local evidence files."""
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return import_module("check_catima_si_evidence")


def row(z: int, a: int, energy: float, calc: float, duplicate: str,
        target: int = 14) -> dict[str, Any]:
    return {"material_z": target, "z": z, "mass_number": a, "energy_mev_per_nucleon": energy,
            "duplicate_group_id": duplicate, "ref_id": "one",
            "native_prediction_electronic_mev_cm2_g": calc, "stopping_native_mev_cm2_g": 10.,
            "signed_relative_difference": calc / 10. - 1.}


@pytest.fixture
def archive() -> dict[str, Any]:
    repeated = row(10, 20, .1, 11., "d1")
    return {"schema_version": "radar.iaea_experimental_stopping_comparison.v1",
            "status": "INCOMPLETE", "normative_export_allowed": False,
            "physical_accuracy_verified": False,
            "rows": [repeated, repeated.copy(), row(10, 20, 1., 5., "d2"),
                     row(8, 16, 5., 10., "d3"), row(92, 238, 600., 1000., "outside_target", 13)],
            "radef_checkpoints": [{"z": 10, "mass_number": 20, "material_z": 14,
                "energy_mev_per_nucleon": 9.3, "measured_let_mev_cm2_mg": 12.,
                "native_electronic_let_mev_cm2_mg": 6., "electronic_signed_relative_difference": -.5,
                "reported_uncertainty_literal": "<3%", "nuclear_subtraction_in_measurement_verified": False}]}


def test_scope_and_exact_numeric_mass(tool: ModuleType, archive: dict[str, Any]) -> None:
    result = tool.evidence(archive, [{"z": 8, "mass_parameter_u": 16.},
                                     {"z": 10, "mass_parameter_u": 20.2},
                                     {"z": 92, "mass_parameter_u": 238.}])
    all_si, distinct = result["iaea_si"], result["iaea_si_exact_raw_unique"]
    assert (all_si["records"], all_si["distinct_raw_records"], all_si["distinct_isotope_energy_keys"],
            all_si["distinct_z"], all_si["distinct_isotopes"]) == (4, 3, 3, 2, 2)
    assert all_si["reference_ids"] == ["one"] and distinct["records"] == 3
    assert all_si["absolute_residual_percent"] == pytest.approx({"p50": 10., "p90": 38., "p95": 44.})
    assert distinct["absolute_residual_percent"]["p90"] == pytest.approx(42.)
    assert result["energy_bands"][1]["records"] == result["energy_bands"][2]["records"] == 2
    assert result["energy_bands"][6]["absolute_residual_percent"]["p50"] is None
    assert result["iaea_si_isotopes"][1]["observed_energies_mev_u"] == [.1, 1.]
    assert result["positive_ost_roster_comparison"] == {
        "same_z_and_numeric_a": [8], "same_z_only": [10], "no_same_z": [92]}
    assert result["iaea_si_u92_record_count"] == 0
    assert len(result["radef_si_separate"]) == 1
    assert result["status"] == "INCOMPLETE" and result["normative_export_allowed"] is False


def test_boundaries_and_small_groups(tool: ModuleType) -> None:
    assert [tool.band(x) for x in tool.EDGES] == [*range(len(tool.EDGES) - 1), len(tool.EDGES) - 2]
    assert tool.quantile([7.], .95) == 7. and tool.quantile([], .9) is None
    for outside in (.009, 100001., float("nan")):
        with pytest.raises(ValueError):
            tool.band(outside)


@pytest.mark.parametrize("key", ["signed_relative_difference", "native_prediction_electronic_mev_cm2_g",
                                 "stopping_native_mev_cm2_g"])
def test_reject_relabelled_comparison(tool: ModuleType, archive: dict[str, Any], key: str) -> None:
    archive["rows"][0][key] = float("nan")
    with pytest.raises(ValueError, match="Residual"):
        tool.evidence(archive, [])


def test_reject_approval_and_unpinned_input(tool: ModuleType, archive: dict[str, Any], tmp_path: Path) -> None:
    archive["normative_export_allowed"] = True
    with pytest.raises(ValueError, match="non-release"):
        tool.evidence(archive, [])
    fake = tmp_path / "fake.json"
    fake.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        tool.read_pinned(fake)


def test_runtime_is_linear_electronic_no_mass_rounding_or_extrapolation(tool: ModuleType) -> None:
    t = SimpleNamespace(mass_parameter_u=16., si_energy=(1., 3., 9.), si_electronic_let=(.01, .03, .02))
    point = {**row(8, 16, 2., 20., "a"), "csv_record_number": 12}
    out = tool.matched_runtime([point, {**point, "mass_number": 17},
                                {**point, "material_z": 13}, {**point, "z": 7}], {8: t})
    assert out["records"] == 1 and out["matched_z"] == [8]
    assert out["points"][0]["table_let_mev_cm2_mg"] == pytest.approx(.02)
    assert out["p50_absolute_table_vs_measured_pct"] == pytest.approx(100.)
    assert out["max_absolute_table_vs_native_pct"] == pytest.approx(0.)
    for e, v in zip(t.si_energy, t.si_electronic_let, strict=True):
        assert tool.matched_runtime([{**point, "energy_mev_per_nucleon": e}],
                                    {8: t})["points"][0]["table_let_mev_cm2_mg"] == v
    with pytest.raises(ValueError, match="no extrapolation"):
        tool.matched_runtime([{**point, "energy_mev_per_nucleon": 10.}], {8: t})
    assert tool.matched_runtime([point], {})["p90_absolute_table_vs_measured_pct"] is None
