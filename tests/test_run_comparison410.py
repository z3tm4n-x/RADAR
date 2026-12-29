"""Comparison inputs and safeguards, without transport or external archives."""

import pytest

from radar.core.units import Unit
from radar.gcr import event_grid
from radar.shielding.electron_al import ElectronAlRangeEnergyTable
from radar.solar_activity.model import build_calculation_solar_activity
from scripts import run_comparison410 as runner
from scripts.check_electrons410 import rows
from scripts.stage410_plan import Case


@pytest.mark.parametrize("mode", ("peak", "cumulative"))
def test_ten_year_reference_matches_stage410_contract(mode):
    case = Case("LEO", "8", mode, years=10, depths=runner.DEPTHS)
    assert case.expected() == runner.SCENARIOS["LEO400_516"].config(mode)
    assert {0.3, 0.316, 3.0, 31.6, 100.0} <= set(runner.DEPTHS)


def test_cycle_year_and_parity_match_capture():
    for key, case in runner.SCENARIOS.items():
        config = case.config("cumulative")
        point = build_calculation_solar_activity(config).point_at_mission_month(0)
        if key.startswith("EQ"):
            assert (point.cycle_number, point.cycle_year, case.years) == (24, 1, 1)
        else:
            year = 1 if key.endswith("_Y1") else 7
            assert (point.cycle_number, point.cycle_year, case.years) == (25, year, 10)
        assert case.q == (0.01 if "_P001" in key else 0.1)


def test_scoped_grid_limits_restore_after_error():
    original = {k: getattr(event_grid, k) for k in runner.DIAGNOSTIC_LIMITS}
    with pytest.raises(RuntimeError):
        with runner.limits_context(True):
            assert all(getattr(event_grid, k) == 2 * v for k, v in original.items())
            raise RuntimeError
    with runner.limits_context(False):
        assert all(getattr(event_grid, k) == v for k, v in original.items())


def test_full_roster_validates_bins_and_units():
    def row(source, kind, z=None, depth=None):
        ion = kind == "ion"
        let = kind.endswith("_let")
        return dict(
            source=source, kind=kind, z=z, depth=depth, mode="peak", table="test",
            x=[1.0, 2.0], y=[0.0, 3.0],
            edges=[0.5, 1.5, 2.5] if source == "erb" or depth is not None else None,
            x_unit=Unit.LET if let else Unit.MEV_PER_NUCLEON if ion else Unit.MEV,
            y_unit=(Unit.DIFFERENTIAL_LET_FLUX if let else
                    Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY if ion else Unit.DIFFERENTIAL_FLUX),
        )

    spectra = [row("gcr", "ion", z) for z in range(2, 93)]
    spectra.extend(row("sep", "ion", z) for z in (2, *range(6, 29)))
    for depth in (None, *runner.DEPTHS):
        spectra.append(row("erb", "electron", depth=depth))
        for source in ("sep", "gcr", "erb"):
            spectra.append(row(source, "proton", depth=depth))
            if depth is not None:
                spectra.append(row(source, "proton_let", depth=depth))
                if source != "erb":
                    spectra.append(row(source, "hze_let", depth=depth))
    runner.validate(spectra, "peak")
    for bad in (spectra[:-1], spectra + spectra[:1], spectra[:-1] + spectra[:1]):
        with pytest.raises(ValueError, match="roster"):
            runner.validate(bad, "peak")
    for change in (dict(edges=[0.1, 0.2, 2.1]), dict(mode="fluence"),
                   dict(y_unit=Unit.DIFFERENTIAL_FLUX), dict(y=[-1.0, 2.0])):
        with pytest.raises(ValueError):
            runner.validate(spectra[:-1] + [dict(spectra[-1], **change)], "peak")


def test_never_overwrite_existing_case(tmp_path):
    runner.write_new_json_report(tmp_path / "radar_EQ1600.json", {})
    with pytest.raises(FileExistsError):
        runner.run_case("EQ1600", tmp_path)


def test_electron_csda_preimage_and_daily_normalization():
    # R(E) = E, uniform incident density 1/day on [0.05, 7].
    key = "K46_01_GEO_P010"
    table = ElectronAlRangeEnergyTable((0.01, 7.0), (0.01, 7.0), (1.0, 1.0))
    native = dict(
        run=key, mode="fluence", source="erb", kind="electron", depth=None,
        x=[0.1, 1.0], edges=[0.05, 0.5, 7.0], y=[3652.5, 3652.5],
    )
    model = [
        native, dict(native, depth=0.1, y=[3652.5, 3652.5 * 6.4 / 6.5]),
        dict(native, depth=10.0, y=[0.0, 0.0]),
    ]
    ref = dict(native, run="capture_" + key, x=[0.05, 7.0], edges=None)
    daily = dict(ref, mode="daily", y=[1.0, 1.0])
    references = [ref, daily, dict(daily, depth=0.1, y=[0.5, 0.5]),
                  dict(daily, depth=10.0, y=[0.0, 0.0])]
    a, b, c, d = rows(key, model, references, table)
    assert a["input_ratio"] == a["fluence_ratio"] == 1
    assert a["incident_mev"] == pytest.approx(0.15)
    assert c["incident_mev"] == pytest.approx(0.6)
    assert c["output_ratio"] == pytest.approx(2 * 6.4 / 6.5)
    assert not b["supported_preimage"] and d["cosrad_over_csda"] is None
    with pytest.raises(ValueError, match="count mismatch"):
        list(rows(key, [native, dict(native, depth=0.1)], references, table))
