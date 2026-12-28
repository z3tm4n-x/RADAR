"""Offline single-energy GL4 responses. No orbit, source weights or project results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from radar.local_cache import CacheEntry, entry
from radar.shielding.mission_native import Array, Responses

_LIMIT = 64 * 1024**2


def prepared_directory() -> Path:
    src = Path(__file__).resolve().parents[2]
    root = src.parent / "local_data" if src.name == "src" else Path(sys.prefix) / "share" / "radar"
    return root / "gl4"


def _read(item: CacheEntry, width: int) -> Array | None:
    data = item.load(_LIMIT)
    if not data or len(data) % (8 * (width + 1)):
        return None
    rows = np.frombuffer(data, dtype="<f8").reshape(-1, width + 1)
    if (not np.isfinite(rows).all() or (rows < 0.).any() or rows[0, 0] <= 0.
            or (np.diff(rows[:, 0]) <= 0.).any() or not np.isin(rows[:, -1], [0., 1.]).all()):
        return None
    return rows


@dataclass
class PreparedRows:
    directory: Path
    identity: bytes
    preparing: bool = False
    reused: int = 0
    computed: int = 0

    def compute(
        self, engine: Responses, energies: list[float], d: float,
        edges: tuple[float, ...], workers: int,
    ) -> Array:
        # A row contains E, the complete response vector and the MT3 flag.
        # Only the source-linear, unsplit, collinear GL4 operator uses this store.
        x = np.asarray(energies, dtype=np.float64)
        if x.ndim != 1 or not np.isfinite(x).all() or (x <= 0.).any() or (np.diff(x) <= 0.).any():
            raise ValueError("Expected strictly increasing positive GL4 energies.")
        coords = np.asarray((d, *edges), dtype="<f8").tobytes()
        item = entry(self.directory, "gl4-rows-v1", self.identity + coords)
        rows = _read(item, len(edges))
        out = np.empty((len(x), len(edges)), dtype=np.float64)
        found = np.zeros(len(x), dtype=bool)
        if rows is not None:
            i = np.searchsorted(rows[:, 0], x).clip(max=len(rows) - 1)
            found = rows[i, 0] == x
            out[found] = rows[i[found], 1:]
        self.reused += int(found.sum())
        if not found.all():
            missing = x[~found]
            out[~found] = engine.compute(missing.tolist(), d, edges, 1, workers)
            self.computed += len(missing)
            if self.preparing:
                extra = np.column_stack((missing, out[~found]))
                if rows is not None:
                    extra = np.vstack((rows, extra))
                    extra = extra[np.argsort(extra[:, 0])]
                payload = extra.astype("<f8", copy=False).tobytes()
                if len(payload) > _LIMIT:
                    raise ValueError("GL4 prepared response exceeds the per-depth limit.")
                item.store(payload)
                if item.load(_LIMIT) != payload:
                    raise OSError(f"Could not verify prepared GL4 data: {item.path}")
        return out
