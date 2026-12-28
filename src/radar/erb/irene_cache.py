"""Store per-block IRENE integrals, not trajectories or project results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from radar.erb.irene_cli import _FILES
from radar.erb.irene_io import IreneSamples
from radar.local_cache import CacheEntry, entry

if TYPE_CHECKING:
    from radar.erb.irene import _MissionIntegral

Vector = NDArray[np.float64]
_DIAGNOSTICS = (
    "lm_positive_90",
    "lm_fill_90",
    "lm_other_90",
    "nonzero_lm_fill_90",
    "missing_pair_90",
    "nonzero_missing_pair_90",
    "zero_vectors",
)


@dataclass(frozen=True)
class Block:
    size: int
    peak: list[float]
    argmax: list[int]
    fluence: list[float] | None
    counts: dict[str, int]
    flux_sha256: str
    adiabat_sha256: str

    @classmethod
    def reduce(
        cls, acc: _MissionIntegral, samples: IreneSamples, size: int, dt: Vector | None
    ) -> Block:
        expanded = acc._expand(samples, size)
        return cls(
            size,
            expanded.max(axis=0).tolist(),
            expanded.argmax(axis=0).tolist(),
            None if dt is None else (dt @ expanded).tolist(),
            samples.diagnostics(),
            samples.flux_sha256,
            samples.adiabat_sha256,
        )

    def valid(self, channels: int, rows: int, probe: bool) -> bool:
        if type(self.size) is not int or self.size != rows or (self.fluence is None) != probe:
            return False
        for array in (self.peak, self.fluence if not probe else self.peak):
            if (
                not isinstance(array, list)
                or len(array) != channels
                or not all(type(v) is float and np.isfinite(v) and v >= 0 for v in array)
            ):
                return False
        return (
            max(self.peak) < 1e30
            and isinstance(self.argmax, list)
            and len(self.argmax) == channels
            and all(type(i) is int and 0 <= i < rows for i in self.argmax)
            and isinstance(self.counts, dict)
            and tuple(self.counts) == _DIAGNOSTICS
            and all(type(n) is int and 0 <= n <= rows for n in self.counts.values())
            and sum(self.counts[k] for k in _DIAGNOSTICS[:3]) == rows
            and all(
                isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h)
                for h in (self.flux_sha256, self.adiabat_sha256)
            )
        )

    def apply(self, acc: _MissionIntegral, times: Vector) -> None:
        if self.fluence is not None:
            channels = np.flatnonzero(self.peak > acc.peak)
            acc.brackets.update(times, channels, np.asarray(self.argmax, dtype=np.intp)[channels])
        self.add_values(acc)

    def add_values(self, acc: _MissionIntegral) -> None:
        """Merge a block once; paired subsets track their peak locations separately."""
        if self.fluence is not None:
            acc.fluence += self.fluence
            acc.rows += self.size
            acc.diagnostics.update(self.counts)
            acc.flux_files.update(bytes.fromhex(self.flux_sha256))
            acc.adiabat_files.update(bytes.fromhex(self.adiabat_sha256))
        np.maximum(acc.peak, self.peak, out=acc.peak)


def block_entry(
    root: Path,
    version: str,
    pair: tuple[_MissionIntegral, _MissionIntegral],
    positions: Vector,
    dt: Vector | None,
) -> CacheEntry:
    # Each call hashes all coordinates in their actual order. Even a one-bit
    # change of UTC, position, duration or either energy grid means a miss.
    digest = sha256(
        json.dumps([version, _FILES, np.__version__, dt is None], sort_keys=True).encode()
    )
    for axis in (positions, dt, *(a for acc in pair for a in (acc.knots, acc.grid))):
        if axis is not None:
            digest.update(str((axis.shape, axis.dtype.str)).encode())
            digest.update(axis.tobytes())
    return entry(root, "irene-mean-v1", digest.digest())


def read_blocks(
    item: CacheEntry, pair: tuple[_MissionIntegral, _MissionIntegral], rows: int, probe: bool
) -> tuple[Block, Block] | None:
    data = item.load(1024**2)
    if data is not None:
        try:
            a, b = json.loads(data)
            parts = Block(**a), Block(**b)
            if all(p.valid(len(acc.grid), rows, probe) for p, acc in zip(parts, pair, strict=True)):
                return parts
        except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
            pass
    return None


def write_blocks(item: CacheEntry, parts: tuple[Block, Block]) -> None:
    item.store(json.dumps([asdict(p) for p in parts], allow_nan=False).encode())
