"""Physical exit intervals for full-domain solar and galactic protons."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from radar.core.constants import (
    DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV,
    PROTON_BAND_EDGES_MEV,
)
from radar.shielding.proton_al import log_bin_edges_from_centers


@dataclass(frozen=True)
class ProtonWindow:
    centers: tuple[float, ...]
    edges: tuple[float, ...]


def _exit_window(samples: tuple[float, ...]) -> ProtonWindow:
    """Split native cells at band boundaries, preserving all other centres.

    The incident endpoint is the last edge. Neither the primary nor the
    reaction operator may extrapolate a half-bin beyond the range table.
    """
    native = log_bin_edges_from_centers(samples)
    if samples[-1] != PROTON_BAND_EDGES_MEV[-1]:
        raise ValueError("Proton source and exit upper bounds must agree.")
    edges = tuple(sorted(set(native[:-1]).union(PROTON_BAND_EDGES_MEV)))
    unchanged = {(a, b): x for a, b, x in zip(native, native[1:], samples)}
    centers = tuple(
        unchanged.get((a, b), sqrt(a * b)) for a, b in zip(edges, edges[1:])
    )
    return ProtonWindow(centers, edges)


GCR_EXIT = _exit_window(DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV)
SEP_EXIT = _exit_window(DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV)
