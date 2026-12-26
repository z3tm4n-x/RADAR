"""Verify sharing of GL4 response samples without extension of mixed source domains."""

from functools import partial
from importlib import import_module
from math import fsum, inf, nextafter
from pathlib import Path
from types import ModuleType

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumQuantity
from radar.core.units import Unit
from radar.shielding.proton_incident_panels import (
    IncidentPanelQuadrature,
    calculate_secondary_panel_spectra,
)
from radar.shielding.resources import load_normative_shielding_tables


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return import_module("stage4_secondary_panel_batch")


def test_varying_native_endpoints_linear_flux_times_quadratic_response(tool: ModuleType) -> None:
    # Integrate EXACTLY y(E) E² by GL4. The naive assumption that all original
    # sources extend to the common outer endpoints would fail dramatically.
    tab = load_normative_shielding_tables()
    rows: list[dict[str, tuple[float, ...]]] = [
        {"x": (20.0, 32.0, 35.0, 65.0), "y": (21.0, 33.0, 36.0, 66.0)},
        {"x": (31.0, 35.0, 40.0), "y": (66.0, 74.0, 84.0)},
        {"x": (120.0, 130.0), "y": (2.0, 2.0)},
    ]
    weights, ledger = tool.panel_weights(
        rows, 0.01, tab.proton_al_range, tab.secondary_proton_kernel
    )
    for i, (row, slope, const) in enumerate(
        zip(rows, (1.0, 2.0, 0.0), (1.0, 4.0, 2.0), strict=True)
    ):
        a, b = row["x"][0], row["x"][-1]
        expect = slope * (b**4 - a**4) / 4 + const * (b**3 - a**3) / 3
        terms = [(e, w) for e, pairs in weights.items() for j, w in pairs if i == j]
        assert all(a <= e <= b for e, _ in terms)
        assert fsum(e**2 * w for e, w in terms) == pytest.approx(expect, rel=1e-14)
        assert ledger[i]["in_response_domain"] == pytest.approx(
            (b - a) * (row["y"][0] + row["y"][-1]) / 2
        )
    assert tool.ends(rows[2], 100.0, 120.0) is None
    with pytest.raises(ValueError, match="straddles"):
        tool.ends(rows[2], 100.0, 129.0)


def test_mass_on_adjacent_floats_is_not_interpolated_via_rounded_energy(tool: ModuleType) -> None:
    a = 125.0
    b = nextafter(a, inf)
    tab = load_normative_shielding_tables()
    weights, ledger = tool.panel_weights(
        [{"x": (a, b), "y": (1.0, 9.0)}], 1.0, tab.proton_al_range, tab.secondary_proton_kernel
    )
    assert ledger[0]["response_resolution_limited_panels"] == 1
    assert set(weights) == {a, b}
    assert fsum(w for p in weights.values() for _, w in p) == pytest.approx(
        (b - a) * 5.0, rel=1e-15, abs=0
    )


def test_unsupported_entrance_mass_remains_explicit(tool: ModuleType) -> None:
    tab = load_normative_shielding_tables()
    row = {"x": (195.0, 200.0, 200.01, 400.0), "y": (1.0, 1.0, 1.0, 1.0)}
    weights, ledger = tool.panel_weights(
        [row], 1.0, tab.proton_al_range, tab.secondary_proton_kernel
    )
    book = ledger[0]
    assert 0 < book["of_which_entrance_above_reaction_max"] < book["in_response_domain"]
    assert book["entire_panel_path_outside_reaction_support"] > 0
    assert max(weights) > 200.0
    assert book["incident_point_integral"] == pytest.approx(205.0)


@pytest.mark.parametrize("subdivisions", [1, 2])
def test_real_81_bin_panel_wrapper_matches_shared_batch_on_same_partition(
    tool: ModuleType, subdivisions: int
) -> None:
    # Same finite endpoints allow a direct, separately implemented wrapper run.
    xs = ((40.1, 40.5, 40.8), (40.1, 40.7, 40.8))
    ys = ((1.0, 1.5, 1.1), (8.0, 7.0, 6.0))
    spec = tuple(
        Spectrum1D(
            x=x,
            y=y,
            x_unit=Unit.MEV,
            y_unit=Unit.DIFFERENTIAL_FLUENCE,
            quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
            particle=Particle.PROTON,
            source=RadiationSource.SEP,
            model="original_finite_panel_test",
        )
        for x, y in zip(xs, ys, strict=True)
    )
    tab = load_normative_shielding_tables()
    direct = calculate_secondary_panel_spectra(
        sources=spec,
        stopping_table=tab.proton_al_range,
        kernel=tab.secondary_proton_kernel,
        thickness_g_cm2=0.1,
        output_energy_centers_mev=tool.OUT,
        options=IncidentPanelQuadrature(subdivisions=subdivisions),
        depth_steps=24,
        survival_integration_steps=64,
    )
    rows = [{"x": s.x, "y": s.y, "mode": "cumulative"} for s in spec]
    builder = partial(tool.panel_weights, subdivisions=subdivisions)
    batch = tool.job(rows, 0.1, preflight=False, builder=builder)
    assert batch["physical_response_calls"] == direct.diagnostics["response_evaluations"]
    for s, r in zip(direct.spectra, batch["rows"], strict=True):
        assert r["integral"] > 0
        assert len(s.y) == 81
        for expected, actual in zip(s.y, r["density_per_mev"], strict=True):
            if expected == 0:
                assert actual == 0
            else:
                assert nextafter(expected, -inf) <= actual <= nextafter(expected, inf)
