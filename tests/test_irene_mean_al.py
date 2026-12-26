"""Replay IRENE Mean products, with no executable or five-year files."""

from dataclasses import replace

import numpy as np
import pytest

from radar.core.units import Unit
from radar.erb import irene_cli
from radar.erb.irene import AE9_MEV, AP9_MEV
from scripts import check_irene_mean_al as replay


def _incident(proton_mev=400.0):
    rows = {}
    for particle, grid, energy in (
        ("proton", AP9_MEV, proton_mev),
        ("electron", AE9_MEV, 1.0),
    ):
        for key, unit, value in (
            ("maximum_flux", Unit.DIFFERENTIAL_FLUX, 1.0),
            ("mission_fluence", Unit.DIFFERENTIAL_FLUENCE, 1e7),
        ):
            y = [value if x == energy else 0.0 for x in grid]
            rows[f"{particle} {key}"] = dict(
                x=list(grid),
                y=y,
                unit=unit.value,
                integral=sum(
                    (a + b) * (hi - lo) / 2 for a, b, lo, hi in zip(y, y[1:], grid, grid[1:])
                ),
            )
    return rows


def test_offline_aluminum_units_fluence_and_identity(monkeypatch):
    monkeypatch.setattr(irene_cli, "run_irene", lambda *a, **k: pytest.fail("Unexpected IRENE"))
    incident = _incident()
    behind = replay.transport("GEO", {**incident, "proton mean_flux": None})
    assert set(behind) == {"0", "0.01", "0.1", "1", "3", "10"}
    assert behind["0"] == incident
    for depth, layer in behind.items():
        assert layer.keys() == incident.keys()
        for key, spectrum in layer.items():
            assert spectrum["unit"] == incident[key]["unit"]
            if depth != "0":
                assert np.dot(spectrum["y"], np.diff(spectrum["edges"])) == pytest.approx(
                    spectrum["integral"]
                )
        for species in ("proton", "electron"):
            peak = np.array(layer[f"{species} maximum_flux"]["y"])
            fluence = layer[f"{species} mission_fluence"]["y"]
            np.testing.assert_allclose(fluence, peak * 1e7, rtol=1e-10)
    assert behind["0.01"]["electron maximum_flux"]["x"][0] < AE9_MEV[0]
    assert behind["0.01"]["proton maximum_flux"]["integral"] > 0


def test_full_grid_secondary_matches_direct_transport():
    # Isolated active channel with measurable production, including the
    # neighbouring adaptive incident panels. No shortened database grid.
    sources = replay._sources("LEO", _incident(proton_mev=4.0))
    source = sources["proton maximum_flux"]
    direct = replay.calculate_erb_proton_shielding_spectrum(
        spectrum=source, tables=replay._tables(), thickness_g_cm2=0.01
    )
    assert direct.secondary.integral_conserved() > 0
    peak = replay._transmit(source, 0.01, None)
    assert peak.bin_edges == direct.total.bin_edges
    np.testing.assert_allclose(peak.y, direct.total.y, rtol=1e-11)
    fluence = replay._transmit(sources["proton mission_fluence"], 0.01, None)
    np.testing.assert_allclose(fluence.y, np.array(direct.total.y) * 1e7, rtol=1e-11)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("x", AP9_MEV[:-1]),
        ("edges", AP9_MEV),
        ("y", [-1.0] * len(AP9_MEV)),
        ("y", [float("nan")] * len(AP9_MEV)),
        ("unit", Unit.DIFFERENTIAL_FLUX.value),
        ("integral", 0.0),
    ],
)
def test_invalid_incident_product(field, bad):
    incident = _incident()
    incident["proton mission_fluence"][field] = bad
    with pytest.raises(ValueError):
        replay.transport("HEO", incident)


def test_missing_or_inconsistent_five_year_product():
    incident = _incident()
    row = incident["electron mission_fluence"]
    row["y"] = [100 * value for value in row["y"]]
    row["integral"] *= 100
    with pytest.raises(ValueError, match="five years"):
        replay.transport("LEO", incident)
    del incident["electron mission_fluence"]
    with pytest.raises(ValueError, match="missing"):
        replay.transport("GEO", incident)


def test_check_zero_shield_and_time_basis():
    source = replay._sources("HEO", _incident())["proton mission_fluence"]
    with pytest.raises(ValueError, match="zero"):
        replay._record(source, replace(source, y=tuple(2 * y for y in source.y)), 0.0)
    with pytest.raises(ValueError, match="time basis"):
        replay._record(source, replace(source, mission_duration_s=1.0), 0.0)
