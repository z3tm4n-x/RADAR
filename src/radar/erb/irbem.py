"""Local IRBEM tracing for the *experimental* historical AE8/AP8 profile."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import hashlib
from importlib import import_module
from math import cos, sin
from pathlib import Path
from threading import Lock
from types import ModuleType

import numpy as np
from numpy.typing import NDArray

from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM
from radar.erb.orbit import ErbOrbitSample
from radar.erb.workers import ae8_pool
from radar.local_cache import CacheEntry, cache_directory, entry

SPACEPY_VERSION = "0.8.0"
JC60 = "Jensen-Cain 1960"
GSFC70 = "GSFC 12/66 extrapolated to 1970"
DIPOLE_NT = 31165.3
# IRBEM AE8_AP8.f:221-227 uses an unsuffixed (REAL*4) literal for 1.2.
AP8_LIMITS = (1.0, 11.0)
AE8_LIMITS = (float(np.float32(1.2)), 12.0)
_IRBEM_LOCK = Lock()
_Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Track:
    """One historical field at all GEO nodes, in their original order."""

    field: str
    shell: _Vector
    ratio: _Vector
    negative_lm_count: int
    irbem_sha256: str | None = None

    def in_range(self, limits: tuple[float, float]) -> NDArray[np.bool_]:
        lower, upper = limits
        return (
            (self.shell >= lower) & (self.shell <= upper)
            & np.isfinite(self.ratio) & (self.ratio > 0)
        )


def map_track(field: str, signed_lm: _Vector, local_nt: _Vector) -> Track:
    """IRBEM fly-in sign convention; bad-data sentinels must not become positive."""
    if signed_lm.ndim != 1 or local_nt.shape != signed_lm.shape:
        raise ValueError("Expected paired IRBEM Lm and field vectors.")
    use = (
        np.isfinite(signed_lm) & (signed_lm != 0) & (np.abs(signed_lm) < 1e30)
        & np.isfinite(local_nt) & (local_nt > 0) & (local_nt < 1e30)
    )
    shell = np.where(use, np.abs(signed_lm), np.nan)
    ratio = np.full(len(shell), np.nan)
    # This B0 is NOT the traced minimum B. TRARA floors the ratio at one.
    ratio[use] = local_nt[use] * shell[use]**3 / DIPOLE_NT
    return Track(field, shell, ratio, int(np.count_nonzero(use & (signed_lm < 0))))


def _geo(samples: tuple[ErbOrbitSample, ...]) -> _Vector:
    """GEO Cartesian coordinates in IRBEM radii, never Astropy earthRad."""
    xyz: _Vector = np.array([
        (sin(s.theta_rad) * cos(s.longitude_rad), sin(s.theta_rad) * sin(s.longitude_rad),
         cos(s.theta_rad)) for s in samples
    ])
    xyz *= np.array([s.radius_km / EARTH_REFERENCE_RADIUS_KM for s in samples])[:, None]
    return xyz


class IrbemError(RuntimeError):
    """The selected local field solver cannot be loaded."""


def historical_modules() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    """Load optional dependencies only for an actual McIlwain calculation."""
    try:
        spacepy = import_module("spacepy")
        coordinates = import_module("spacepy.coordinates")
        irbempy = import_module("spacepy.irbempy")
        time = import_module("spacepy.time")
    except (ImportError, OSError, RuntimeError) as exc:
        raise IrbemError(
            "AE8/AP8 McIlwain requires local SpacePy 0.8.0 with IRBEM "
            "(install radar-radiation[mcilwain]); no fallback to IGRF."
        ) from exc
    if spacepy.__version__ != SPACEPY_VERSION:
        raise IrbemError(f"AE8/AP8 McIlwain requires SpacePy {SPACEPY_VERSION}.")
    return spacepy, coordinates, irbempy, time


def irbem_binary_sha256() -> str:
    """Identify the file selected by SpacePy, not a similarly named neighbour."""
    _, _, irbempy, _ = historical_modules()
    try:
        path = Path(irbempy.irbemlib._name)
        if not path.is_absolute():
            raise IrbemError("IRBEM did not identify an absolute binary path.")
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except (OSError, AttributeError, TypeError) as exc:
        raise IrbemError("Cannot identify the local IRBEM binary used by SpacePy.") from exc


def historical_tracks(samples: tuple[ErbOrbitSample, ...]) -> tuple[Track, Track]:
    """One JC60 and one GSFC track; no external field or network data."""
    jc, gsfc = _historical_fields(samples, ((JC60, 2), (GSFC70, 3)))
    return jc, gsfc


def historical_peak_track(samples: tuple[ErbOrbitSample, ...]) -> Track:
    """AP8 MIN and AE8 MAX share JC60; no GSFC tracing for peak-only probes."""
    return _historical_fields(samples, ((JC60, 2),))[0]


def _trace_chunk(internal: int, digest: str, chunk: _Vector) -> _Vector:
    """One bounded IRBEM request; keep mutable Fortran state process-local."""
    spacepy, coordinates, irbempy, time = historical_modules()
    if irbem_binary_sha256() != digest:
        raise IrbemError("IRBEM binary changed during historical field tracing.")
    with _IRBEM_LOCK:
        previous = spacepy.config["ncpus"]
        try:
            spacepy.config["ncpus"] = 1
            result = irbempy.get_Lstar(
                time.Ticktock(["1984-12-31T00:00:00"] * len(chunk), "ISO"),
                coordinates.Coords(chunk, "GEO", "car", use_irbem=True),
                alpha=[90], extMag="0", options=[0, 1, 2, 0, internal],
            )
        finally:
            spacepy.config["ncpus"] = previous
    values = np.empty((len(chunk), 2))
    for j, key in enumerate(("Lm", "Blocal")):
        data = np.asarray(result[key], dtype=float).ravel()
        if len(data) != len(chunk):
            raise ValueError(f"IRBEM returned an incomplete {key} vector.")
        values[:, j] = data
    return values


def _historical_fields(
    samples: tuple[ErbOrbitSample, ...], fields: tuple[tuple[str, int], ...],
) -> tuple[Track, ...]:
    if not samples:
        raise ValueError("AE8/AP8 requires a non-empty orbit sample grid.")
    digest = irbem_binary_sha256()
    xyz = _geo(samples)
    root = cache_directory()
    pool = ae8_pool()

    def trace(field: str, internal: int) -> Track:
        values = np.empty((len(xyz), 2))
        pending: list[tuple[_Vector, _Vector, CacheEntry | None]] = []
        # Keep the original ordering and cache boundaries, independent of workers.
        for start in range(0, len(xyz), 8192):
            chunk = xyz[start:start + 8192]
            target = values[start:start + len(chunk)]
            item = None
            if root is not None:
                recipe = (SPACEPY_VERSION, digest, field, internal, "1984-12-31",
                          "GEO/car", 90, "0", (0, 1, 2, 0), chunk.shape)
                item = entry(root, "irbem-v1", repr(recipe).encode() + chunk.astype("<f8").tobytes())
                payload = item.load(target.nbytes)
                if payload is not None and len(payload) == target.nbytes:
                    target[:] = np.frombuffer(payload, dtype="<f8").reshape(target.shape)
                    continue
            pending.append((chunk, target, item))

        solve = partial(_trace_chunk, internal, digest)
        # A peak refinement round can fit in a single cache entry. Split also
        # that case, without changing any coordinates or the solver options.
        block = 8192 if pool is None else (2048 if len(pending) > 4 else 512)
        parts = [(chunk[i:i+block], target[i:i+block]) for chunk, target, _ in pending
                 for i in range(0, len(chunk), block)]
        chunks = (chunk for chunk, _ in parts)
        results = (pool.map(solve, chunks) if pool is not None and len(parts) > 1
                   else map(solve, chunks))
        for (_, dest), raw in zip(parts, results, strict=True):
            dest[:] = raw
        for _, target, item in pending:
            if item is not None:
                item.store(target.astype("<f8").tobytes())
        # Preserve native sentinels in the cache and reapply all range checks.
        return replace(map_track(field, values[:, 0], values[:, 1]), irbem_sha256=digest)

    return tuple(trace(field, internal) for field, internal in fields)
