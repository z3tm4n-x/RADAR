"""Orbit-only replay controls, without the private caches or an IRENE installation."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.check_irene_reduction410 import _check_species, replay


def test_cache_miss_does_not_run_irene_or_create_files(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A read-only check must not start IRENE")

    monkeypatch.setattr("radar.erb.irene.run_irene", forbidden)
    with pytest.raises(FileNotFoundError, match="missing or invalid IRENE block"):
        replay(Path(__file__), "GEO", False, {})


def test_block_peak_includes_probes_but_fluence_does_not():
    grid = [1.0, 2.0, 3.0]
    parts = [
        SimpleNamespace(peak=[4.0, 1.0, 0.0], fluence=[2.0, 1.0, 0.0]),
        SimpleNamespace(peak=[1.0, 3.0, 0.0], fluence=[1.0, 2.0, 0.0]),
        SimpleNamespace(peak=[5.0, 2.0, 0.0], fluence=None),
    ]
    peak = dict(x=grid, y=[5.0, 3.0, 0.0], unit="cm^-2 s^-1 MeV^-1")
    fluence = dict(x=grid, y=[3.0, 3.0, 0.0], unit="cm^-2 MeV^-1")
    rows = {"proton maximum_flux": peak, "proton mission_fluence": fluence}
    assert _check_species(grid, parts, rows, "proton") == (1, 0)
    with pytest.raises(ValueError, match="block maximum"):
        _check_species(grid, parts[:-1], rows, "proton")
    fluence["y"][0] += 1
    with pytest.raises(ValueError, match="block sum"):
        _check_species(grid, parts, rows, "proton")
    fluence["y"] = [3.0, 3.0, 1e-40]
    with pytest.raises(ValueError, match="zero mask"):
        _check_species(grid, parts, rows, "proton")
