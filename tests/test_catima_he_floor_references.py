"""Synthetic scope, dimensions, and endpoint checks for the He reference reader."""
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from radar.validation.nist_astar import AstarArchive, AstarMaterial, AstarRow, load_astar_archive


@pytest.fixture(scope="module")
def modules() -> tuple[ModuleType, ModuleType]:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return import_module("check_catima_he_floor_references"), import_module("iaea_stopping_reference")


def fixture_records(read: ModuleType, rows: list[dict[str, str]]) -> Any:
    raw = []
    for i, overrides in enumerate(rows, 2):
        baseline = dict.fromkeys(read.DATA_HEADER, "")
        baseline.update(projectile_name="He", target_name="Al", phase="s", energy="40",
                        energy_unit="keV", ion_isotope="4.0", stopping_power=".5",
                        stopping_unit="MeV/(mg/cm2)", ref_id="X")
        baseline.update(overrides)
        raw.append(read.SourceRecord(i, tuple(baseline[k] for k in read.DATA_HEADER)))
    ref = read.ReferenceRecord(2, ("X", "identifier", "author", "example", "1980"))
    return read.IaeaArchive(tuple(raw), (ref,), (), ())


def test_al_floor_scope_and_units(modules: tuple[ModuleType, ModuleType]) -> None:
    tool, read = modules
    data = fixture_records(read, [{}, {"energy": "0.001", "energy_unit": "MeV/u", "stopping_power": ".01"},
        {"energy": "40.001"}, {"ion_isotope": ""}, {"ion_isotope": "3.0"}, {"phase": "g"},
        {"target_name": "AlN"}, {"ref_id": "ICRU49"}, {"projectile_name": "H"}])
    out = tool.observations(data, "Al")
    assert (out["explicit_he4_records"], out["min_kev_per_u"], out["max_kev_per_u"]) == (2, 1, 10)
    assert out["central_values_below_curve"] == 1
    assert out["minimum_ratio_record"]["observed_over_curve"] == pytest.approx(10. / 96.3963187044)
    assert out["minimum_ratio_record"]["csv_record_number"] == 3
    assert out["nonmodel_isotope_tokens_before_energy_selection"] == {"4.0": 3, "3.0": 1, "": 1}
    assert out["by_ref"][0]["doi"] == "identifier"


def test_si_separate_max_and_equal_threshold(modules: tuple[ModuleType, ModuleType]) -> None:
    tool, read = modules
    data = fixture_records(read, [{"target_name": "Si", "stopping_power": "1"},
                                  {"target_name": "Si", "energy": "5", "stopping_power": ".7"}])
    out = tool.observations(data, "Si")
    assert out["central_values_at_or_above_1_mev_cm2_mg"] == 1
    assert out["maximum_electronic_let_record"]["electronic_let_mev_cm2_mg"] == 1.
    assert "observed_over_curve" not in out["observations"][0]
    assert tool.observations(data, "Al")["minimum_ratio_record"] is None
    with pytest.raises(ValueError):
        tool.observations(data, "Al2O3")


def test_astar_csda_is_not_projected_range(modules: tuple[ModuleType, ModuleType]) -> None:
    tool, read = modules
    native = tuple(AstarRow(e, 8., 2., e / 10, .5) for e in (.001, .035, .04, .045))
    result = tool.report(fixture_records(read, []), AstarArchive((AstarMaterial(13, "Al", native),), "sha", ()))
    node = result["astar_he4_al"][2]
    assert (node["energy_mev_total"], node["total_mev_cm2_g"], node["range_csda_g_cm2"],
            node["range_projected_g_cm2"]) == (.04, 10., .004, .002)
    assert result["physical_bound_established"] is False
    assert result["normative_export_allowed"] is False


def test_unpinned_archives_fail_closed(modules: tuple[ModuleType, ModuleType], tmp_path: Path) -> None:
    _, read = modules
    fake = tmp_path / "fake"
    fake.write_bytes(b"not the reference")
    with pytest.raises(ValueError, match="IAEA archive hash"):
        read.load_archives(fake, fake)
    with pytest.raises(ValueError, match="SHA256"):
        load_astar_archive(fake)
