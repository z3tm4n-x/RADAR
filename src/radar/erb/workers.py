"""Opt-in local AE8/AP8 workers. Only uncached numerical blocks start processes."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from multiprocessing import get_context
import os

_pool: ContextVar[ProcessPoolExecutor | None] = ContextVar("ae8_pool", default=None)


def ae8_pool() -> ProcessPoolExecutor | None:
    return _pool.get()


@contextmanager
def ae8_workers(workers: int | None = None) -> Iterator[int]:
    """CLI opts in. Plain library calls stay serial, including calls inside workers."""
    if workers is None:
        workers = min(6, os.cpu_count() or 1)
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("AE8/AP8 requires 1 to 6 workers.")
    with ExitStack() as stack:
        # Never fork a loaded Fortran library or share mutable COMMON blocks.
        pool = None
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("spawn"),
            ))
        token = _pool.set(pool)
        try:
            yield workers
        finally:
            _pool.reset(token)
