"""Kuznetsov coordinates must not inherit AP8 field or map conventions."""

from importlib.util import find_spec
from math import pi
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from radar.erb import kn_field as kn
from radar.erb.orbit import ErbOrbitSample


def _solver(monkeypatch: pytest.MonkeyPatch, solver: Mock) -> dict[str, int]:
    config = {"ncpus": 4}
    modules = (
        SimpleNamespace(config=config), SimpleNamespace(Coords=Mock()),
        SimpleNamespace(get_Lstar=solver), SimpleNamespace(Ticktock=Mock()),
    )
    monkeypatch.setattr(kn, "historical_modules", lambda: modules)
    return config


def test_coordinate_normalization_and_invalid_traces(monkeypatch: pytest.MonkeyPatch) -> None:
    solver = Mock(side_effect=[
        {"Lm": [[1.0], [1.5], [-1.5], [0.0], [-1e31]], "Blocal": [24000, 12000, 1, 1, 1]},
        {"Lm": [1e31, np.nan, 1, 1, 1], "Blocal": [1, 1, 0, np.inf, -1e31]},
        {"Lm": [[1.2]], "Blocal": [20000]},
    ])
    config = _solver(monkeypatch, solver)
    monkeypatch.setattr(kn, "_BATCH", 5)
    samples = (ErbOrbitSample(7000., pi / 2, 0.),) * 11
    shell, ratio = kn.kn_coordinates(samples)
    assert solver.call_count == 3 and config["ncpus"] == 4
    np.testing.assert_equal(shell, [1., 1.5, *([np.nan] * 8), 1.2])
    np.testing.assert_allclose(ratio, [0.8, 1.35, *([np.nan] * 8), 1.152])


def test_invalid_response_restores_spacepy_config(monkeypatch: pytest.MonkeyPatch) -> None:
    solver = Mock(return_value={"Lm": [1.2, 1.3], "Blocal": [20_000.]})
    config = _solver(monkeypatch, solver)
    with pytest.raises(ValueError, match="non-empty"):
        kn.kn_coordinates(())
    with pytest.raises(ValueError, match="Blocal"):
        kn.kn_coordinates((ErbOrbitSample(7000., pi / 2, 0.),) * 2)
    assert config["ncpus"] == 4


@pytest.mark.skipif(find_spec("spacepy") is None, reason="optional local SpacePy/IRBEM")
def test_igrf_observation_epoch_replay(tmp_path: Path) -> None:
    # Windows libgfortran can fail to load under pytest descriptor capture.
    src = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [sys.executable, "-B", __file__], stdin=subprocess.DEVNULL, capture_output=True,
        env=dict(os.environ, SPACEPY=str(tmp_path), PYTHONPATH=src), timeout=60, check=True,
    )


if __name__ == "__main__":
    # GEO at 1.2 IRBEM radii, 2005-04-15 UTC. Direct SpacePy 0.8.0
    # get_Lstar (Lm) and get_Bfield (local nT), without the RADAR wrapper.
    samples = tuple(ErbOrbitSample(1.2 * 6371.2, pi / 2, lon) for lon in (0., pi / 2, pi))
    shell, ratio = kn.kn_coordinates(samples)
    expected = np.array([1.2378242677755806, 1.1346285449044662, 1.1666109253760906])
    local_nt = np.array([16763.68084617879, 22718.64040313874, 19561.178400876026])
    np.testing.assert_allclose(shell, expected, rtol=1e-8)
    np.testing.assert_allclose(ratio, local_nt / (30000. / expected**3), rtol=1e-8)
