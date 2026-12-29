"""Only explicit Appendix B.9 zeros are printable as missing-ion zeros."""

import json
from types import SimpleNamespace

import pytest

from radar import __main__ as cli
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig
from radar.core.types import AssessmentMode
from radar.core.units import Unit
from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from radar.sep.hze_spectrum import OST_SEP_HZE_B9_RESOURCE
from radar.sep.ion_columns import sep_ion_tsv
from radar.sep.model import ost_sep_required_hze_ions
from scripts.compare_spectra410 import sep_display_zeros


def spectrum(z, symbol, mode, view, *, offset=0., **extra):
    let = view == "let"
    orbit = view == "orbit"
    if let:
        unit = Unit.DIFFERENTIAL_LET_FLUX if mode == "peak" else Unit.DIFFERENTIAL_LET_FLUENCE
    else:
        unit = (Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY if mode == "peak"
                else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY)
    meta = dict(
        source="sep", particle="hze", species_aggregate="false", species_z=str(z),
        species_symbol=symbol, assessment_mode=mode.value, angular_basis="omnidirectional_4pi",
        axis_kind="linear_energy_transfer" if let else "kinetic_energy_per_nucleon",
        location="on_orbit" if orbit else "behind_shield",
        ordinate_basis="point_sample" if orbit else "bin_average", completeness="complete",
        model_dataset_refs=json.dumps([OST_SEP_HZE_B9_RESOURCE]),
    )
    if not orbit:
        meta.update(bin_edges="[0, 2, 4]", shielding_material="Al",
                    shielding_areal_density_g_cm2="0.10000000000000001")
    meta.update(extra)
    return output_table_from_rows(
        table_id=f"z{z}", title=symbol, kind=OutputTableKind.SPECTRUM,
        columns=(OutputTableColumn("x", "x", Unit.LET if let else Unit.MEV_PER_NUCLEON),
                 OutputTableColumn("value", "value", unit)),
        rows=({"x": 1. + offset, "value": float(z)}, {"x": 3., "value": float(2 * z)}),
        metadata=meta,
    )


@pytest.mark.parametrize("view", ["orbit", "energy", "let"])
@pytest.mark.parametrize("mode", [AssessmentMode.PEAK, AssessmentMode.CUMULATIVE])
def test_export_preserves_active_ions_and_inserts_only_explicit_zeros(view, mode):
    ions = ost_sep_required_hze_ions()
    tables = [spectrum(z, s, mode, view) for z, s in reversed(ions)]
    tables.append(spectrum(3, "Li", mode, view, source="gcr"))
    text = sep_ion_tsv(tables, mode=mode, view=view, depth=None if view == "orbit" else .1)
    assert ("s^-1" in text) == (mode == "peak")
    assert "INCOMPLETE" not in text
    header, *rows = [line.split("\t")[-27:] for line in text.splitlines()[1:]]
    assert header[:5] == ["He", "Li", "Be", "B", "C"] and header[-1] == "Ni"
    for i, row in enumerate(rows, 1):
        assert row[1:4] == ["0"] * 3
        assert [float(row[z - 2].replace(",", ".")) for z, _ in ions] == [i*z for z, _ in ions]


def test_missing_is_not_zero_and_unknown_rosters_are_rejected():
    mode = AssessmentMode.PEAK
    he = spectrum(2, "He", mode, "orbit")

    def render(*tables):
        return sep_ion_tsv(tables, mode=mode, view="orbit", depth=None)

    lines = render(he).splitlines()
    assert "INCOMPLETE" in lines[1] and lines[-1].split("\t")[2:6] == ["0", "0", "0", "—"]
    for bad in [he, spectrum(3, "Li", mode, "orbit"), spectrum(6, "C", mode, "orbit", offset=.1),
                spectrum(6, "C", mode, "orbit", model_dataset_refs='["diagnostic://custom"]')]:
        with pytest.raises(ValueError):
            render(he, bad)
    with pytest.raises(ValueError):
        render(spectrum(3, "Li", mode, "orbit", source="gcr"))


def test_cli_preserves_native_fluence_and_rejects_bad_depth(monkeypatch, tmp_path):
    cfg = CalculationConfig(mission=MissionConfig(2026, 5), orbit=OrbitConfig.circular(400., 51.6),
                            assessment_mode=AssessmentMode.CUMULATIVE)
    he = spectrum(2, "He", cfg.assessment_mode, "let")
    project = SimpleNamespace(calculation_config=cfg, algorithm_id="audit", result_sha256="b"*64,
                              program_version="0.2.1", calculation_result=SimpleNamespace(output_tables=(he,)))
    monkeypatch.setattr(cli, "read_project_file", lambda _: project)
    path = tmp_path / "let.tsv"
    args = ["show", "project.json", "--sep-ion-table", "let", "--tsv", str(path)]
    for tail in ([], ["--al", "1"], ["--al", "nan"]):
        assert cli.main(args + tail) == 1
        assert not path.exists()
    assert cli.main(args + ["--al", "0.1"]) == 0
    assert "Флюенс за САС" in path.read_text(encoding="utf-8-sig")
    assert cli.main(args + ["--al", "0.1"]) == 1


def test_comparison_adds_zero_columns_but_rejects_missing_active_species():
    records = [dict(source="sep", kind="ion", mode=m, depth=None, z=z, x=[1, 2], edges=None,
                    y=[1, 1]) for m in ("peak", "fluence") for z, _ in ost_sep_required_hze_ions()]
    zeros = list(sep_display_zeros(records))
    assert [r["z"] for r in zeros] == [3, 4, 5]*2
    assert all(r["y"] == [0, 0] and r["status"] == "model_zero" for r in zeros)
    with pytest.raises(ValueError):
        list(sep_display_zeros(records[:-1]))
