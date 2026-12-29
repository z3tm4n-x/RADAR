"""Fixed-epoch field coordinates for the Kuznetsov–Nikolayeva diagnostic."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from radar.erb.irbem import _geo, _IRBEM_LOCK, historical_modules
from radar.erb.orbit import ErbOrbitSample

EPOCH_UTC = "2005-04-15T00:00:00"
DIPOLE_NT = 30_000.0
_BATCH = 8192


def kn_coordinates(
    samples: tuple[ErbOrbitSample, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return McIlwain L and B_local/(30000 nT / L³) in sample order.

    The observing epoch is fixed, not the mission start date. Do not use
    AP8's field, dipole moment, sign convention or lower bound on B/B0.
    A failed or loss-cone trace leaves both coordinates NaN.
    """
    if not samples:
        raise ValueError("Kuznetsov coordinates require a non-empty orbit grid.")
    spacepy, coordinates, irbempy, time = historical_modules()
    xyz = _geo(samples)
    shell = np.empty(len(samples))
    local_nt = np.empty_like(shell)
    # SpacePy's worker count and the IRBEM Fortran state are process-global.
    with _IRBEM_LOCK:
        previous = spacepy.config["ncpus"]
        try:
            spacepy.config["ncpus"] = 1
            for start in range(0, len(samples), _BATCH):
                block = xyz[start:start + _BATCH]
                size = len(block)
                result = irbempy.get_Lstar(
                    time.Ticktock([EPOCH_UTC] * size, "ISO"),
                    coordinates.Coords(block, "GEO", "car", use_irbem=True),
                    # No drift shell; daily IGRF initialization, no external field.
                    alpha=[90], extMag="0", options=[0, 1, 2, 0, 0],
                )
                for key, target in (("Lm", shell), ("Blocal", local_nt)):
                    values = np.asarray(result[key], dtype=np.float64)
                    if values.shape not in ((size,), (size, 1)):
                        raise ValueError(f"Unexpected IRBEM {key} shape: {values.shape}.")
                    target[start:start + size] = values.ravel()
        finally:
            spacepy.config["ncpus"] = previous

    # IRBEM can return negative Lm for atmospheric losses and ±1e31 sentinels.
    valid = (shell > 0) & (shell < 1e30) & (local_nt > 0) & (local_nt < 1e30)
    shell[~valid] = np.nan
    ratio = np.full_like(shell, np.nan)
    ratio[valid] = local_nt[valid] * shell[valid]**3 / DIPOLE_NT
    return shell, ratio
