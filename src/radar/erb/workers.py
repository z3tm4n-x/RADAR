"""Bounded local execution for the two engineering belt models."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from multiprocessing import get_context
import os
from typing import TypeVar

_pool: ContextVar[ProcessPoolExecutor | None] = ContextVar("ae8_pool", default=None)
_mean_limit: ContextVar[int | None] = ContextVar("irene_mean_limit", default=None)
_T = TypeVar("_T")
_R = TypeVar("_R")


def ae8_pool() -> ProcessPoolExecutor | None:
    return _pool.get()


@contextmanager
def ae8_workers(workers: int | None = None) -> Iterator[int]:
    """CLI opts in. Plain library calls stay serial, including calls inside workers."""
    if workers is None:
        workers = min(6, os.cpu_count() or 1)
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("ERB requires 1 to 6 workers.")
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


@contextmanager
def erb_workers(workers: int | None = None) -> Iterator[int]:
    """Share a CLI limit, not a process pool: IRENE launches its own executables."""
    with ae8_workers(workers) as limit:
        token = _mean_limit.set(limit)
        try:
            yield limit
        finally:
            _mean_limit.reset(token)


def mean_limit() -> int | None:
    return _mean_limit.get()


def ordered_pairs(
    compute: Callable[[_T], _R], source: Iterator[_T], limit: int | None,
) -> Iterator[_R]:
    """Bound live AP9/AE9 pairs; never enqueue an entire multi-year mission."""
    width = max(1, (limit or 2) // 2)
    if width == 1:
        yield from map(compute, source)
        return
    pending: deque[Future[_R]] = deque()
    with ThreadPoolExecutor(max_workers=width) as pool:
        for item in source:
            pending.append(pool.submit(compute, item))
            if len(pending) == width:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
