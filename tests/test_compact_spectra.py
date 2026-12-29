from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from radar.compact_spectra import compact_proton_tsv
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig
from radar.core.spectra import ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AngularBasis,
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.output_tables import (
    OutputTable,
    output_table_from_snapshot,
    output_table_snapshot,
    spectrum_output_table,
)


def _table(s: Spectrum1D, **metadata: str) -> OutputTable:
    t = spectrum_output_table(table_id="test", title="test", spectrum=s, metadata=metadata)
    return output_table_from_snapshot(output_table_snapshot(t))


ORBIT = Spectrum1D(
    x=(1., 3., 5.), y=(0., 4., 0.), x_unit=Unit.MEV, y_unit=Unit.DIFFERENTIAL_FLUENCE,
    quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE, particle=Particle.PROTON,
    source=RadiationSource.SEP, model="test", assessment_mode=AssessmentMode.CUMULATIVE,
    angular_basis=AngularBasis.OMNIDIRECTIONAL_4PI,
    axis_kind=SpectrumAxisKind.KINETIC_ENERGY, location=SpectrumLocation.ON_ORBIT,
    completeness=SpectrumCompleteness.COMPLETE,
)
AL = replace(
    ORBIT, x=(1., 4.), y=(0., 6.), bin_edges=(0.5, 3., 5.),
    ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE, location=SpectrumLocation.BEHIND_SHIELD,
    shielding=ShieldingDescriptor("aluminium", 0.1), completeness=SpectrumCompleteness.INCOMPLETE,
)


def test_combines_point_and_bin_averages_without_truncating_their_domains() -> None:
    thicker = replace(AL, shielding=ShieldingDescriptor("aluminium", 10.), y=(2., 2.))
    tsv = compact_proton_tsv(
        [_table(thicker), _table(AL), _table(ORBIT)], source="sep", mode="cumulative"
    )
    assert "INCOMPLETE" in tsv and "см⁻²·МэВ⁻¹" in tsv
    assert "пересекают исходные интервалы" in tsv
    assert tsv.splitlines()[1:6] == [
        "От, МэВ\tДо, МэВ\tНа орбите\tAl 0,1 г/см²\tAl 10 г/см²",
        "0,5\t1\t—\t0\t2",
        "1\t2\t1\t0\t2",
        "2\t5\t2,333333\t4\t2",
        "Интеграл\tсм⁻²\t8\t12\t9",
    ]


def test_keeps_dense_tail_and_rejects_integral_or_service_products() -> None:
    peak = replace(
        ORBIT, x=tuple(100. * i for i in range(1, 1001)), y=(0.,)*999+(6.,),
        assessment_mode=AssessmentMode.PEAK, quantity=SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
        y_unit=Unit.DIFFERENTIAL_FLUX,
    )
    integral = replace(peak, quantity=SpectrumQuantity.PEAK_INTEGRAL_FLUX, y_unit=Unit.INTEGRAL_FLUX)
    mean = replace(peak, quantity=SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX)
    skip = [_table(ORBIT), _table(integral), _table(mean), _table(peak, component="secondary")]
    with pytest.raises(ValueError, match="Нет дифференциальных"):
        compact_proton_tsv(skip, source="sep", mode="peak")
    tsv = compact_proton_tsv([*skip, _table(peak)], source="sep", mode="peak")
    assert len(tsv.splitlines()) <= 24
    assert "50000\t100000\t0,006" in tsv
    assert "Интеграл\tсм⁻²·с⁻¹\t300" in tsv


def test_unavailable_belt_data_is_not_a_measured_zero() -> None:
    empty = replace(AL, source=RadiationSource.ERB, y=(0., 0.))
    table = _table(empty, radbelt_trace_support="unavailable")
    text = compact_proton_tsv([table], source="erb", mode="cumulative")
    assert "Интеграл\tсм⁻²\t—" in text
    assert "Неполное покрытие ЕРПЗ" in text


def test_missing_map_is_scoped_to_its_column() -> None:
    limited = replace(AL, source=RadiationSource.ERB, y=(0., 0.))
    confirmed = replace(ORBIT, source=RadiationSource.ERB, y=(0., 0., 0.))
    text = compact_proton_tsv(
        [_table(confirmed), _table(limited, radbelt_trace_support="unavailable")],
        source="erb", mode="cumulative",
    )
    assert "Интеграл\tсм⁻²\t0\t—" in text


def test_zero_bands_do_not_cross_unknown_range() -> None:
    s = replace(ORBIT, x=(1., 1000., 10000., 100000.), y=(0., 0., 0., 1.))
    text = compact_proton_tsv([_table(s)], source="sep", mode="cumulative")
    assert text.splitlines()[2] == "1\t10000\t0"
    assert "Интеграл\tсм⁻²\t45000" in text


def test_cli_table_no_recalculation_or_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from radar import __main__ as cli

    project = SimpleNamespace(
        algorithm_id="audit", result_sha256="b" * 64, program_version="0.2.0",
        calculation_result=SimpleNamespace(output_tables=(_table(ORBIT), _table(AL))),
        calculation_config=CalculationConfig(
            mission=MissionConfig(2026, 5), orbit=OrbitConfig.circular(400., 51.6),
            assessment_mode=AssessmentMode.CUMULATIVE,
        ),
    )
    monkeypatch.setattr(cli, "read_project_file", lambda _: project)
    args = ["show", "project.json", "--proton-table", "sep"]
    assert cli.main(args) == 0
    expected = capsys.readouterr().out
    assert "Протоны СКЛ" in expected
    assert "b" * 64 in expected and "audit" in expected
    assert "51,6°" in expected and "P превышения = 0,1" in expected
    path = tmp_path / "table.tsv"
    args.extend(["--tsv", str(path)])
    assert cli.main(args) == 0
    assert cli.main(args) == 1
    assert path.read_text(encoding="utf-8-sig") == expected
    assert cli.main(["show", "project.json", "--tsv", str(path)]) == 1


@pytest.mark.parametrize("bad", [
    replace(AL, shielding=ShieldingDescriptor("Cu", 1.)),
    replace(AL, y_unit=Unit.INTEGRAL_FLUENCE),
    replace(AL, angular_basis=None),
    AL,
])
def test_prevents_mixing_material_units_or_duplicate_columns(bad: Spectrum1D) -> None:
    with pytest.raises(ValueError):
        compact_proton_tsv([_table(AL), _table(bad)], source="sep", mode="cumulative")
