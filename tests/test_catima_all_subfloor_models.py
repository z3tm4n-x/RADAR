"""Portable controls for the batch sub-floor envelopes; no third-party binaries required."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
from scipy.integrate import quad  # type: ignore[import-untyped]


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return import_module("check_catima_all_subfloor_models")


@pytest.mark.parametrize("target,expected", [(13, .889054331726), (14, .927243143170)])
def test_velocity_stays_on_constant_ionization_branch(tool: ModuleType, target: int,
                                                       expected: float) -> None:
    assert tool.max_relative_velocity(target) == pytest.approx(expected, rel=1e-10)
    assert expected < 1 and 10/(25*tool.VF[target]**2) < 1


def test_all_supported_ions_electronic_branch_and_endpoint(tool: ModuleType) -> None:
    assert len(tool.EXPECTED_Z) == 84 and set(range(84, 90)).isdisjoint(tool.EXPECTED_Z)
    for z in tool.EXPECTED_Z:
        for t in (13, 14):
            e = tool.electronic(z, t, 6012.3)
            assert e.p == (.45 if z == 2 else .35 if t == 14 and z <= 19 else .5)
            assert e(10.) == pytest.approx(6012.3, rel=2e-15)
            assert 0 < e(1e-8) < e(.01) < e(1) < e(5) < e(10)
            assert e(1e-6) / e(1.) == pytest.approx(1e-6**e.p)


@pytest.mark.parametrize("z,mass,al_e,si_e", [
    (2, 4., 515.5848718423177, 559.9782824301006), (19, 39.1, 2000., 5500.),
    (20, 40.1, 2000., 5500.), (92, 238., 6151.164877210138, 7318.891884563776)])
def test_encloses_independent_quadrature_every_path(tool: ModuleType, z: int, mass: float,
                                                    al_e: float, si_e: float) -> None:
    al, si = tool.electronic(z, 13, al_e), tool.electronic(z, 14, si_e)
    n = tool.nuclear(z, mass, 13, 26.9815)
    simple, result = tool.paths(mass, al, si, n, 128)
    # x=sqrt(u) regularizes the low-energy integrable singularity. Independent
    # quadrature uses the project's original transcription of CATIMA nuclear stopping.
    def integrand(x: float) -> float:
        u = x*x
        st = al(u) + tool.native.nuclear_stopping(z, mass, 13, 26.9815, u/1000)
        return float(.002*mass*x/st)
    prior = float("inf")
    for t in tool.THRESHOLDS:
        row = result[str(t)]
        if t > si_e/1000:
            assert set(row.values()) == {0.}
            continue
        lo, mid, hi = tool.crossing(si, t)
        if t:
            assert si(lo) < t*1000 < si(hi) and si(mid) == pytest.approx(t*1000, rel=1e-14)
        else:
            assert lo == mid == hi == 0
        exact = quad(integrand, mid**.5, 10**.5, epsabs=1e-14, epsrel=1e-10)[0]
        assert 0 < row["lower_g_cm2"] <= exact <= row["upper_g_cm2"] <= simple
        assert row["estimate_g_cm2"] == pytest.approx(exact, rel=7e-5)
        assert exact < prior
        prior = exact


def test_analytic_electronic_only_witness(tool: ModuleType) -> None:
    class Power:
        p = .5

        def __init__(self, value: float) -> None:
            self.value = value

        def __call__(self, u: float) -> float:
            return self.value*float(u**.5)

    al, si = Power(300.), Power(2000.)
    simple, result = tool.paths(20., al, si, tool.Nuclear(.2, 0.), 256)
    for t in tool.THRESHOLDS:
        start = min(10., (t*.5)**2)
        exact = .04/300*(10**.5-start**.5)
        assert result[str(t)]["lower_g_cm2"] <= exact <= result[str(t)]["upper_g_cm2"]
    assert simple == pytest.approx(.04*10**.5/300, rel=2e-10)


def test_inputs_fail_closed(tool: ModuleType, tmp_path: Path) -> None:
    for z, t, v in ((88, 14, 100.), (6, 8, 100.), (6, 14, float("nan"))):
        with pytest.raises(ValueError):
            tool.electronic(z, t, v)
    with pytest.raises(ValueError, match="indistinguishable"):
        tool.crossing(tool.electronic(6, 14, 5000.), 5)
    with pytest.raises(ValueError, match="nuclear branch"):
        tool.nuclear(1, 1000., 1, 1000.)
    bad = tmp_path / "fake"
    bad.write_bytes(b"{}")
    with pytest.raises(ValueError, match="pinned"):
        tool.run(bad)
