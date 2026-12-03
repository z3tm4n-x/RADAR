"""Transfer, complete input cells, and represented first-generation matrix semantics."""

from importlib import import_module
from math import fsum, sqrt
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumQuantity
from radar.core.units import Unit
from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.resources import load_normative_shielding_tables


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return import_module("stage4_secondary_batch_operator")


def test_unequal_native_cell_widths_partial_crossing_and_unknown_input(tool: ModuleType) -> None:
    s = ProtonAlRangeEnergyTable((1.0, 1000.0), (1.0, 1000.0), (1.0, 1.0))
    data = [
        {"x": (1.0, 100.0, 201.0, 300.0), "y": (1.0, 2.0, 3.0, 4.0)},
        {"x": (80.0, 201.0, 330.0), "y": (2.0, 1.0, 0.0)},
    ]
    w, ledger = tool.prepare(data, 2.0, s, 200.0)
    assert set(w) == {80.0, 100.0, 201.0}
    assert w[201.0] == [
        (0, pytest.approx((sqrt(201 * 300) - sqrt(100 * 201)) * 3.0)),
        (1, pytest.approx(sqrt(201 * 330) - sqrt(80 * 201))),
    ]
    assert ledger[0]["outside_complete_range_cell"] > 0
    assert ledger[0]["entire_centre_path_outside_reaction_support"] > 0
    assert ledger[1]["entire_centre_path_outside_reaction_support"] == 0
    assert ledger[1]["of_which_entrance_above_reaction_max"] == w[201.0][1][1]
    with pytest.raises(ValueError):
        tool.prepare([{"x": (4.0, 8.0), "y": (-1.0, 1.0)}], 2.0, s, 200.0)


def test_l1_does_not_cancel_equal_integral_and_zero_not_relative_pass(tool: ModuleType) -> None:
    a = {"edges_mev": [1.0, 2.0, 3.0], "unit": "cm^-2", "counts": [2.0, 0.0]}
    b = {**a, "counts": [0.0, 2.0]}
    m = tool.compare(a, b)
    assert m["integral_difference_over_fine"] == 0 and m["bin_count_l1_over_fine"] == 2
    assert m["fine_positive_coarse_zero"] == m["coarse_positive_fine_zero"] == 1
    z = {**a, "counts": [0.0, 0.0]}
    assert tool.compare(z, z)["bin_count_l1_over_fine"] is None
    assert tool.compare(a, z)["both_zero_integrals"] is False
    with pytest.raises(ValueError):
        tool.compare(a, {**b, "unit": "cm^-2 s^-1"})


def test_zero_shield_no_kernel_calls_and_zero_output(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(**kw: Any) -> Any:
        pytest.fail("Identically zero generation requested a nuclear reaction response.")

    monkeypatch.setattr(tool.inner, "_single_incident_secondary_response", forbidden)
    row = {"x": (4.0, 8.0), "y": (2.0, 1.0), "mode": "peak"}
    out = tool.job([row], 0.0, preflight=False)
    assert out["physical_response_calls"] == 0
    assert out["rows"][0]["integral"] == 0
    assert out["rows"][0]["unit"] == "cm^-2 s^-1"
    assert not any(out["rows"][0]["counts"])


def test_all_81_bins_match_ordinary_transport_without_factoring(tool: ModuleType) -> None:
    # Genuine resident MF3/MF6 tables; neighbouring 203 MeV can enter the evaluated
    # reaction window within the shield, whereas 350 MeV stays unsupported.
    x, y = (30.0, 60.0, 120.0, 203.0, 350.0), (1.0, 2.0, 4.0, 3.0, 5.0)
    s = Spectrum1D(
        x=x,
        y=y,
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE,
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        particle=Particle.PROTON,
        source=RadiationSource.SEP,
        model="synthetic_orbit_test",
    )
    tables = load_normative_shielding_tables(include_hze=False)
    direct = tool.inner.calculate_secondary_proton_spectrum_through_al(
        incident_spectrum=s,
        stopping_table=tables.proton_al_range,
        kernel=tables.secondary_proton_kernel,
        thickness_g_cm2=1.0,
        output_energy_centers_mev=tool.OUT,
        depth_steps=24,
        survival_integration_steps=64,
    )
    rows = (
        {"x": x, "y": y, "mode": "cumulative"},
        {"x": x, "y": tuple(3 * n for n in y), "mode": "peak"},
    )
    result = tool.job(list(rows), 1.0, preflight=False)
    assert result["physical_response_calls"] == 4
    first, second = result["rows"]
    assert first["integral"] > 0 and first["attenuation_missing_for_represented_output"]
    assert first["unit"] == "cm^-2" and second["unit"] == "cm^-2 s^-1"
    for d, n, triple in zip(
        direct.y, first["density_per_mev"], second["density_per_mev"], strict=True
    ):
        assert n == pytest.approx(d, rel=2.0e-11, abs=0)
        assert triple == pytest.approx(3 * n, rel=2.0e-14, abs=0)
    assert first["integral"] == fsum(first["counts"])
