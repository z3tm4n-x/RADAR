"""Portable checks of the conditional bound; no external CATIMA code is shipped."""
from importlib import import_module
from math import log
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return import_module("check_catima_he_subfloor_model")


def test_analytic_monotonicity_inequalities_and_rounded_ceilings(tool: ModuleType) -> None:
    bmax = log(10.)
    # P' = .1266-.002858 b + b²*(.07206-.0454 b+.007375 b²).
    assert .1266-.002858*bmax > 0 and .0454**2 < 4*.07206*.007375
    assert bmax < 7.6  # correction factor nondecreasing
    al, si = 515.5848718423177, 559.9782824301006
    c = tool.ceilings(al, si)
    assert c["al_lower_coefficient_mev_cm2_g"] == pytest.approx(96.3963187044, rel=1e-10)
    assert c["al_analytic_upper_g_cm2"] == pytest.approx(.0002676929002362, rel=1e-10)
    assert c["si_max_electronic_let_mev_cm2_mg"] == pytest.approx(.5599782824301, rel=1e-10)
    assert c["al_analytic_upper_g_cm2"] < c["al_rounded_upper_g_cm2"] == .000268
    assert c["si_max_electronic_let_mev_cm2_mg"] < c["si_rounded_upper_mev_cm2_mg"] < 1.
    for z, s in ((13, al), (14, si)):
        assert tool.electronic_at(10., z, s) == s
        assert tool.charge_factor(.01, z) == tool.charge_factor(1., z)
        assert tool.electronic_at(.01, z, s)/tool.electronic_at(1., z, s) == pytest.approx(.01**.45)


@pytest.mark.parametrize("u,z", [(0.,13), (-1.,14), (10.01,13), (float("nan"),14), (5.,6)])
def test_outside_domain_rejected(tool: ModuleType, u: float, z: int) -> None:
    with pytest.raises(ValueError):
        tool.charge_factor(u,z)


def test_ceiling_and_input_pin_fail_closed(tool: ModuleType, tmp_path: Path) -> None:
    for al, si in ((1., 559.), (515., 561.), (float("inf"), 550.), (515., float("nan"))):
        with pytest.raises(ValueError):
            tool.ceilings(al, si)
    f = tmp_path / "unauthenticated.json"
    f.write_bytes(b"{}")
    with pytest.raises(ValueError, match="pinned"):
        tool.run(f)
