"""Opt-in local cache for numerical intermediates, never executable objects."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import tempfile
from typing import Iterator

_directory: ContextVar[Path | None] = ContextVar("radar_cache", default=None)


@contextmanager
def local_cache(directory: Path | None) -> Iterator[None]:
    """The caller owns/trusts the local directory; no implicit global cache."""
    if directory is None:
        yield
        return
    root = directory.resolve()
    if root.as_posix().startswith("//"):
        raise ValueError("A local cache directory is required.")
    root.mkdir(exist_ok=True, parents=True)
    token = _directory.set(root)
    try:
        yield
    finally:
        _directory.reset(token)


@dataclass(frozen=True)
class CacheEntry:
    path: Path
    key: bytes

    def load(self, limit: int) -> bytes | None:
        try:
            with self.path.open("rb") as stream:
                digest = stream.read(32)
                data = stream.read(limit + 1)
        except OSError:
            return None
        if not data or len(data) > limit or sha256(self.key + data).digest() != digest:
            return None
        return data

    def store(self, data: bytes) -> None:
        # Atomic publish even for concurrent identical computations. A full
        # disk must never suppress or change a calculated spectrum.
        try:
            with tempfile.TemporaryDirectory(dir=self.path.parent) as folder:
                temp = Path(folder) / "pending"
                temp.write_bytes(sha256(self.key + data).digest() + data)
                temp.replace(self.path)
        except OSError:
            return


def cache_directory() -> Path | None:
    return _directory.get()


def entry(root: Path, namespace: str, identity: bytes) -> CacheEntry:
    key = sha256(namespace.encode("ascii") + b"\0" + identity).digest()
    return CacheEntry(root / f"{namespace}-{key.hex()}.bin", key)
