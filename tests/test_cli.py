from datetime import UTC, datetime

import pytest

import radar.project_io as project_io
from radar.__main__ import main
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig
from radar.core.result import CalculationResult, InputDataInfo
from radar.core.types import AssessmentMode, DoseQuantity, OrbitType, RadiationSource
from radar.core.units import Unit
from radar.project_io import (
    calculate_and_save_project_file,
    read_project_file,
    save_project_file,
)
from radar.spectral_coverage import spectral_coverage_table
from radar.standard_output_tables import (
    DoseByThicknessPoint,
    SourceContribution,
    dose_by_thickness_output_table,
    source_contribution_output_table,
)


def _calculation_config() -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=2028, lifetime_years=7),
        orbit=OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0),
        kp=4,
    )


def _calculation_result_for_config(config: CalculationConfig) -> CalculationResult:
    result = CalculationResult(config=config)
    result = result.set_input_data_info(
        InputDataInfo(
            name="\u0421\u0410",
            source="\u041e\u0421\u0422 134-1044-2007",
            table_id="ost_134_1044_2007_table_g_1_wolf_numbers",
            values=(
                ("level", config.mission.solar_activity_level.value),
                ("cycle_years", "1, 2, 3"),
                ("wolf_numbers", "11.5, 33.9, 100.8"),
            ),
        )
    )
    result = result.set_output_table(
        dose_by_thickness_output_table(
            table_id="dose_by_thickness",
            title="\u0414\u043e\u0437\u0430 \u043f\u043e \u0442\u043e\u043b\u0449\u0438\u043d\u0435 \u0437\u0430\u0449\u0438\u0442\u044b",
            points=tuple(
                DoseByThicknessPoint(
                    thickness_g_cm2=thickness,
                    value=0.0,
                )
                for thickness in config.shielding.thicknesses_g_cm2
            ),
            dose_quantity=config.dose_quantity,
            value_unit=config.dose_unit,
            metadata={"status": "test_stub"},
        )
    )
    return result.set_output_table(
        source_contribution_output_table(
            table_id="source_contributions",
            title="\u0412\u043a\u043b\u0430\u0434\u044b \u0438\u0441\u0442\u043e\u0447\u043d\u0438\u043a\u043e\u0432 \u0438\u0437\u043b\u0443\u0447\u0435\u043d\u0438\u044f",
            contributions=(
                SourceContribution(source=RadiationSource.SEP, value=0.0),
                SourceContribution(source=RadiationSource.GCR, value=0.0),
                SourceContribution(source=RadiationSource.ERB, value=0.0),
            ),
            value_title="\u0417\u043d\u0430\u0447\u0435\u043d\u0438\u0435",
            value_unit=config.dose_unit,
            metadata={"status": "test_stub"},
        )
    )


def _stub_project_io_execute_calculation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def execute(config: CalculationConfig) -> CalculationResult:
        return _calculation_result_for_config(config)

    monkeypatch.setattr(project_io, "execute_calculation", execute)


def test_main_init_creates_project_file(tmp_path, capsys) -> None:
    output_path = tmp_path / "input.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "geo",
        ],
    )
    restored = read_project_file(output_path)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert restored.calculation_result is None
    assert restored.calculation_config.mission.launch_year == 2028
    assert restored.calculation_config.mission.lifetime_years == 7
    assert restored.calculation_config.kp == 3
    assert restored.calculation_config.shielding.thicknesses_g_cm2 == (
        0.01, 0.1, 0.3, 0.5, 1.0, 3.0, 5.0, 7.0, 10.0,
    )
    assert restored.calculation_config.orbit.perigee_altitude_km == 35786.0
    assert "Файл проекта RADAR создан" in captured.out


def test_main_init_creates_circular_project_file(tmp_path) -> None:
    output_path = tmp_path / "input.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "circular",
            "--altitude-km",
            "550",
            "--inclination-deg",
            "97.6",
            "--kp",
            "5",
        ],
    )
    restored = read_project_file(output_path)

    assert exit_code == 0
    assert restored.calculation_config.orbit.perigee_altitude_km == 550.0
    assert restored.calculation_config.orbit.inclination_deg == 97.6
    assert restored.calculation_config.kp == 5


def test_main_init_accepts_shield_thicknesses(tmp_path) -> None:
    output_path = tmp_path / "input.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "geo",
            "--shield-thickness",
            "2.0",
            "--shield-thickness",
            "0.5",
            "--shield-thickness",
            "1.0",
        ],
    )
    restored = read_project_file(output_path)

    assert exit_code == 0
    assert restored.calculation_config.shielding.thicknesses_g_cm2 == (
        0.5,
        1.0,
        2.0,
    )


def test_main_init_accepts_solar_activity_level(tmp_path) -> None:
    output_path = tmp_path / "input.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "geo",
            "--solar-cycle-level",
            "maximum",
        ],
    )
    restored = read_project_file(output_path)

    assert exit_code == 0
    assert restored.calculation_config.mission.solar_activity_level.value == "maximum"


def test_main_init_accepts_peak_mode_and_sep_probability(tmp_path) -> None:
    output_path = tmp_path / "peak.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "geo",
            "--assessment-mode",
            "peak",
            "--sep-exceedance-probability",
            "0.1",
        ],
    )
    config = read_project_file(output_path).calculation_config

    assert exit_code == 0
    assert config.assessment_mode is AssessmentMode.PEAK
    assert config.dose_quantity is DoseQuantity.DOSE_RATE
    assert config.dose_unit is Unit.RAD_PER_SECOND
    assert config.mission.sep_exceedance_probability == pytest.approx(0.1)


@pytest.mark.parametrize(
    "apogee,geometry,title,code",
    [
        ("400", OrbitType.CIRCULAR, "Максимальный поток", "peak"),
        ("39700", OrbitType.ELLIPTIC, "Флюенс", "cumulative"),
    ],
)
def test_init_infers_geometry_and_keeps_stable_mode_codes(
    tmp_path, capsys, apogee, geometry, title, code,
) -> None:
    path = str(tmp_path / "input.radar.json")
    assert main([
        "init", path, "--launch-year", "2026", "--lifetime-years", "5",
        "--perigee-km", "400", "--apogee-km", apogee, "--inclination-deg", "51.6",
        "--assessment-mode", title, "--kp", "2",
    ]) == 0
    config = read_project_file(path).calculation_config
    assert config.orbit.orbit_type is geometry
    assert config.assessment_mode.value == code
    assert config.kp == 2
    assert f"Режим расчёта: {title}" in capsys.readouterr().out
    assert main(["show", path]) == 0
    output = capsys.readouterr().out
    assert "Тип орбиты" not in output
    assert f"Режим расчёта: {title}" in output
    assert "Kp: 2 (постоянный сценарий" in output
    assert "НЭК и АКЛ — по приложению В ОСТ 134-1044-2007" in output
    assert "среднее проникновение на орбиту за САС" in output
    assert "ГКЛ: поток и проникновение совмещены по модельным месяцам" in output
    assert ("СКЛ: статистический максимум; ГКЛ: максимум по модельным месяцам" in output) == (code == "peak")


@pytest.mark.parametrize("kp", range(10))
def test_kp_init_show_roundtrip(tmp_path, capsys, kp):
    path = str(tmp_path / "mission.json")
    assert main([
        "init", path, "--launch-year", "2026", "--lifetime-years", "5",
        "--perigee-km", "400", "--apogee-km", "400", "--inclination-deg", "51.6",
        "--assessment-mode", "peak", "--kp", str(kp),
    ]) == 0
    assert read_project_file(path).calculation_config.kp == kp
    assert f"Kp: {kp} (постоянный сценарий" in capsys.readouterr().out
    assert main(["show", path]) == 0
    assert f"Kp: {kp} (постоянный сценарий" in capsys.readouterr().out


@pytest.mark.parametrize("options", [
    ["--apogee-km", "400"],
    ["--perigee-km", "400", "--apogee-km", "399"],
    ["--perigee-km", "400", "--apogee-km", "401", "--altitude-km", "400"],
    ["--perigee-km", "400", "--apogee-km", "400", "--argument-of-perigee-deg", "90"],
])
def test_init_rejects_ambiguous_or_incomplete_heights(tmp_path, options) -> None:
    path = tmp_path / "invalid.radar.json"
    assert main(["init", str(path), "--launch-year", "2026", "--lifetime-years", "5",
                 *options]) == 1
    assert not path.exists()


def test_main_init_accepts_elliptic_orbit_inputs(tmp_path) -> None:
    output_path = tmp_path / "elliptic.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "elliptic",
            "--perigee-km",
            "500",
            "--apogee-km",
            "40000",
            "--inclination-deg",
            "63.4",
            "--argument-of-perigee-deg",
            "270",
        ],
    )
    orbit = read_project_file(output_path).calculation_config.orbit

    assert exit_code == 0
    assert orbit.orbit_type is OrbitType.ELLIPTIC
    assert orbit.perigee_altitude_km == pytest.approx(500.0)
    assert orbit.apogee_altitude_km == pytest.approx(40000.0)
    assert orbit.inclination_deg == pytest.approx(63.4)
    assert orbit.argument_of_perigee_deg == pytest.approx(270.0)


def test_main_init_rejects_incomplete_elliptic_orbit(tmp_path, capsys) -> None:
    output_path = tmp_path / "invalid-elliptic.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "elliptic",
            "--perigee-km",
            "500",
        ],
    )

    assert exit_code == 1
    assert "нужны одновременно --perigee-km и --apogee-km" in capsys.readouterr().err


def test_main_init_rejects_invalid_shield_thickness(tmp_path, capsys) -> None:
    output_path = tmp_path / "input.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "geo",
            "--shield-thickness",
            "0",
        ],
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Shield thicknesses must be positive" in captured.err


def test_main_init_rejects_circular_orbit_without_altitude(tmp_path, capsys) -> None:
    output_path = tmp_path / "input.radar.json"

    exit_code = main(
        [
            "init",
            str(output_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "circular",
        ],
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Для круговой орбиты укажите --altitude-km" in captured.err


def test_main_run_keeps_input_and_rejects_accidental_replacement(
    tmp_path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.radar.json"
    created_at = datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC)

    save_project_file(
        input_path,
        _calculation_config(),
        created_at=created_at,
    )

    _stub_project_io_execute_calculation(monkeypatch)

    exit_code = main(["run", str(input_path)])
    assert read_project_file(input_path).calculation_result is None
    result_path = input_path.with_name("input.radar.result.json")
    restored = read_project_file(result_path)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert restored.created_at == created_at.isoformat()
    assert restored.calculation_result is not None
    assert restored.calculation_config.kp == 4  # Persisted projects keep their own Kp.
    assert "Расчёт проекта RADAR сохранён" in captured.out
    before = result_path.read_bytes()
    assert main(["run", str(input_path)]) == 1
    assert result_path.read_bytes() == before
    assert main(["run", str(input_path), "--overwrite"]) == 0
    assert main(["verify", str(result_path)]) == 0
    assert main(["verify", str(input_path)]) == 1


@pytest.mark.parametrize("years,q", [("5", "0.95"), ("100", "0.1")])
def test_init_checks_sep_coefficients_before_writing(tmp_path, capsys, years, q):
    dest = tmp_path / "unsupported.json"
    assert main(["init", str(dest), "--launch-year", "2026", "--lifetime-years", years,
                 "--sep-exceedance-probability", q]) == 1
    assert not dest.exists()
    error = capsys.readouterr().err
    assert "СКЛ: n=" in error and f"q={q}" in error


def test_init_marks_extended_probability_and_needs_explicit_overwrite(tmp_path, capsys):
    dest = tmp_path / "extension.json"
    args = ["init", str(dest), "--launch-year", "2026", "--lifetime-years", "5",
            "--sep-exceedance-probability", "0.001"]
    assert main(args) == 0
    assert "расширение по таблицам" in capsys.readouterr().out
    original = dest.read_bytes()
    assert main(args) == 1
    assert dest.read_bytes() == original
    assert main([*args, "--overwrite"]) == 0


def test_main_run_writes_output_project_file(
    tmp_path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.radar.json"
    output_path = tmp_path / "output.radar.json"

    save_project_file(
        input_path,
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    _stub_project_io_execute_calculation(monkeypatch)

    exit_code = main(["run", str(input_path), "--output", str(output_path)])
    original = read_project_file(input_path)
    restored = read_project_file(output_path)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert original.calculation_result is None
    assert restored.calculation_result is not None
    assert str(output_path) in captured.out


def test_main_run_reports_missing_input_file(tmp_path, capsys) -> None:
    input_path = tmp_path / "missing.radar.json"

    exit_code = main(["run", str(input_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Ошибка RADAR: файл не найден" in captured.err
    assert str(input_path) in captured.err


@pytest.mark.parametrize("flags, expected", [
    ([], ()),
    (["--let-threshold", "1.53", "--let-threshold", "30"], (1.53, 30.0)),
])
def test_run_passes_exact_let_thresholds(tmp_path, monkeypatch, flags, expected):
    source = tmp_path / "input.json"
    saved = save_project_file(source, _calculation_config())
    calls = []

    def run(path, *, let_thresholds, **kwargs):
        calls.append((path, let_thresholds))
        return saved

    monkeypatch.setattr("radar.__main__.calculate_project_file", run)
    assert main(["run", str(source), *flags]) == 0
    assert calls == [(source, expected)]


@pytest.mark.parametrize("with_coverage", [True, False])
def test_show_spectral_coverage_reads_saved_facts_without_modifying_file(
    tmp_path, capsys, with_coverage,
) -> None:
    config = _calculation_config()
    result = CalculationResult(config=config)
    if with_coverage:
        result = result.set_output_table(spectral_coverage_table(result))
    path = tmp_path / "saved.json"
    save_project_file(path, config, calculation_result=result)
    before = path.read_bytes()
    assert main(["show", str(path), "--spectral-coverage"]) == 0
    text = capsys.readouterr().out
    if with_coverage:
        assert "№9 all_proton_energy | нет таблицы" in text
        assert "Нормативный выпуск: не разрешён" in text
    else:
        assert "нет сохранённого реестра" in text and "№9" not in text
    assert path.read_bytes() == before


def test_main_show_project_without_result(tmp_path, capsys) -> None:
    input_path = tmp_path / "input.radar.json"

    save_project_file(
        input_path,
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    exit_code = main(["show", str(input_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Год запуска: 2028" in captured.out
    assert "Срок миссии, лет: 7" in captured.out
    assert "Уровень цикла СА: средний уровень цикла" in captured.out
    assert "Вероятность превышения СКЛ: 0.1" in captured.out
    assert "Kp: 4" in captured.out
    assert "Геометрия защиты: sphere" in captured.out
    assert "Толщины защиты, г/см²:" in captured.out
    assert "0.01" in captured.out
    assert "10.0" in captured.out
    assert "Результат расчёта: отсутствует" in captured.out
    assert "Выходные таблицы: отсутствуют" in captured.out


def test_main_show_project_with_result(
    tmp_path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "output.radar.json"
    _stub_project_io_execute_calculation(monkeypatch)

    calculate_and_save_project_file(
        input_path,
        _calculation_config(),
        created_at=datetime(2028, 1, 2, 3, 4, 5, tzinfo=UTC),
    )

    exit_code = main(["show", str(input_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Результат расчёта: есть" in captured.out
    assert "Исходные данные расчёта: СА" in captured.out
    assert "Документ: ОСТ 134-1044-2007" in captured.out
    assert "Таблица: ost_134_1044_2007_table_g_1_wolf_numbers" in captured.out
    assert "Уровень цикла СА: средний уровень цикла" in captured.out
    assert "Годы цикла СА:" in captured.out
    assert "Числа Вольфа:" in captured.out
    assert "dose_by_thickness" in captured.out
    assert "source_contributions" in captured.out


def test_main_run_preserves_solar_activity_in_protocol(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.radar.json"
    output_path = tmp_path / "output.radar.json"

    exit_code = main(
        [
            "init",
            str(input_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "geo",
            "--solar-cycle-level",
            "minimum",
        ],
    )
    assert exit_code == 0

    _stub_project_io_execute_calculation(monkeypatch)

    exit_code = main(["run", str(input_path), "--output", str(output_path)])
    restored = read_project_file(output_path)

    assert exit_code == 0
    assert restored.calculation_config.mission.solar_activity_level.value == "minimum"
    assert {
        (entry["section"], entry["parameter"], entry["value"])
        for entry in restored.calculation_protocol
    } >= {
        ("Миссия", "Уровень цикла СА", "минимальный уровень цикла"),
    }


def test_main_run_uses_configured_shield_thicknesses(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.radar.json"
    output_path = tmp_path / "output.radar.json"

    exit_code = main(
        [
            "init",
            str(input_path),
            "--launch-year",
            "2028",
            "--lifetime-years",
            "7",
            "--orbit",
            "geo",
            "--shield-thickness",
            "0.25",
            "--shield-thickness",
            "0.75",
        ],
    )
    assert exit_code == 0

    _stub_project_io_execute_calculation(monkeypatch)

    exit_code = main(["run", str(input_path), "--output", str(output_path)])
    restored = read_project_file(output_path)

    assert exit_code == 0
    assert restored.calculation_result is not None

    dose_table = next(
        table
        for table in restored.calculation_result.output_tables
        if table.table_id == "dose_by_thickness"
    )
    thickness_column_index = tuple(
        column.key for column in dose_table.columns
    ).index("thickness_g_cm2")
    assert [row.cells[thickness_column_index] for row in dose_table.rows] == [
        0.25,
        0.75,
    ]


def test_main_show_reports_missing_input_file(tmp_path, capsys) -> None:
    input_path = tmp_path / "missing.radar.json"

    exit_code = main(["show", str(input_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Ошибка RADAR: файл не найден" in captured.err
    assert str(input_path) in captured.err


def test_main_rejects_missing_command() -> None:
    try:
        main([])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("Expected SystemExit for missing command.")
