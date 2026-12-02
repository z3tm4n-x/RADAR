"""Analytic controls for a conditional range-to-rest bound; no CATIMA archive required."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_catima_he_floor_impact

    return check_catima_he_floor_impact


def _integral(a: float, b: float) -> float:
    return (b-a) * (a+b)/2  # exact for rho(E)=E


@pytest.mark.parametrize("d,r0,expected", [
    (0., .1, (0., 0., 0.)),
    (2., .1, (1.5, 1.305, .195)),      # E incident support = [1,3], r(E)=E
    (2., 4., (1.5, 0., 1.5)),          # bound exceeds shield: cannot prove stopping
    (4., .1, (4., 4., 0.)),            # entire band above finite source support
    (2., 0., (1.5, 1.5, 0.)),          # hypothetical zero upper bound
])
def test_conditional_direct_partition(
    audit: ModuleType, d: float, r0: float, expected: tuple[float, float, float],
) -> None:
    assert audit.subfloor_band(d, r0, 1., 3., lambda r: r, _integral) == pytest.approx(expected)


def test_narrow_output_does_not_subtract_two_large_cumulatives(audit: ModuleType) -> None:
    def integral(a: float, b: float) -> float:
        # Enormous intensity on [1,2), then unit intensity; totals round to identical floats.
        return max(0., min(b, 2.) - a)*1e30 + max(0., b - max(a, 2.))
    u, stop, possible = audit.subfloor_band(3., .000268, 1., 4., lambda x: x, integral)
    assert u == stop and possible == pytest.approx(.000268, rel=1e-12)


@pytest.mark.parametrize("r", [-.01, float("inf"), float("nan"), True])
def test_reject_invalid_conditional_range(audit: ModuleType, r: float) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        audit.subfloor_band(1., r, 1., 3., lambda x: x, _integral)


def test_do_not_silently_zero_width_when_roundoff_collapses_endpoints(audit: ModuleType) -> None:
    with pytest.raises(ValueError, match="narrower"):
        audit.subfloor_band(1., 1e-20, 1., 3., lambda x: x, _integral)
    with pytest.raises(ValueError, match="collapsed"):
        audit.subfloor_band(1., .01, 1., 3., lambda x: 2., _integral)


def test_pinned_model_required_before_reading_other_inputs(audit: ModuleType, tmp_path: Path) -> None:
    bad = tmp_path / "bad.gz"
    bad.write_bytes(b"not-a-matrix")
    with pytest.raises(ValueError, match="model report SHA-256"):
        audit.run(tmp_path / "absent", tmp_path / "absent", bad)


def test_other_ions_counted_directly_not_as_difference_from_he(audit: ModuleType) -> None:
    missing = {84, 85, 86, 87, 88, 89, 91}
    rows = [{"z": z, "missing_pair": z in missing, "source_integral": 0.,
             "source_exactly_zero_on_declared_grid": True,
             "values": None if z in missing else
             {"unresolved_low_residual_integral": 1.e30 if z == 2 else 1.}}
            for z in range(2, 93)]
    assert audit.other_ions_bound(rows, "gcr") == 83.
    rows[82]["source_integral"] = .001  # Z=84 lacks a pair, so positive input cannot be discarded.
    with pytest.raises(ValueError, match="Missing ion"):
        audit.other_ions_bound(rows, "gcr")
