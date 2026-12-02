"""Independent branch-integration and zero-denominator checks for the orbit replay."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumQuantity
from radar.core.units import Unit
from radar.shielding.hze_si_let import HzeSiLetTable


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("check_gcr_zero_let_fix")


def _source() -> Spectrum1D:
    return Spectrum1D(x=(1., 2., 4., 6.), y=(1., 2., 4., 6.), x_unit=Unit.MEV_PER_NUCLEON,
                      y_unit=Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY, particle=Particle.HZE,
                      source=RadiationSource.GCR, quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
                      model="branch witness")


def test_oracle_uses_both_preimages_and_a_plateau_on_lower_bin_edge(runner: ModuleType) -> None:
    # j(E)=E. L=1..3 on E=1..3, plateau L=3 on [3,4], then 3..1 on [4,6].
    table = HzeSiLetTable(2, "He", 4., 2., (1., 3., 4., 6.), (1., 3., 3., 1.),
                          (1., 3., 3., 1.), (0., 0., 0., 0.))
    assert runner.oracle_cells(_source(), table, (1., 2., 3., 4.)) == (7., 7., 3.5)


def test_report_distinguishes_empty_cells_from_lost_or_new_population(runner: ModuleType) -> None:
    rows = [{"orbit": "GEO", "mode": "peak", "ion": "He",
             "counts": [(0., 1., 0.), (0., 0., 1.), (0., 0., 1.)]}]
    coarse, fine = runner._changes(rows, "counts", (1., 2., 3., 4.))
    assert coarse["both_zero"] == coarse["lost_at_refinement"] == coarse["ge_1pct"] == 1
    assert coarse["worst"]["relative_to_refined"] == 1.
    assert fine["both_zero"] == 2 and fine["below_1pct"] == 1


def test_positive_fingerprint_sees_changes_with_same_trapezoid_integral(runner: ModuleType) -> None:
    source = _source()
    perturbed = replace(source, y=(1., 2.+1., 4.-.75, 6.))
    assert perturbed.integral_conserved() == source.integral_conserved()
    left, right = hashlib.sha256(), hashlib.sha256()
    runner._record_hash(left, ("case",), source)
    runner._record_hash(right, ("case",), perturbed)
    assert left.digest() != right.digest()
