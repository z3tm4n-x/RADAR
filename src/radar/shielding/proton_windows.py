"""Physical exit intervals for point-sampled proton sources."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from radar.core.constants import (
    DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV,
    PROTON_BAND_EDGES_MEV,
)
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers


@dataclass(frozen=True)
class ProtonWindow:
    centers: tuple[float, ...]
    edges: tuple[float, ...]


def _window(samples: tuple[float, ...], splits: tuple[float, ...]) -> ProtonWindow:
    native = log_bin_edges_from_centers(samples)
    internal = (x for x in splits if native[0] < x < samples[-1])
    edges = tuple(sorted({*native[:-1], samples[-1], *internal}))
    unchanged = {(a, b): x for a, b, x in zip(native, native[1:], samples)}
    centers = tuple(unchanged.get((a, b), sqrt(a * b)) for a, b in zip(edges, edges[1:]))
    return ProtonWindow(centers, edges)


def ap9_exit_window(
    samples: tuple[float, ...], table: ProtonAlRangeEnergyTable, depth: float,
) -> ProtonWindow:
    """Split the exit grid at the last reachable primary energy before averaging.

    The last AP9 sample is an endpoint, not the centre of an extra half-bin.
    Keep the interval from the CSDA cutoff to the source endpoint for the
    independently computed secondaries, even if all primaries have stopped.
    """
    remaining = table.range_at_energy(samples[-1]) - depth
    if depth > 0 and remaining > table.range_g_cm2[0]:
        cutoff = table.energy_at_range(remaining)
        return _window(samples, (cutoff,))
    return _window(samples, ())


def _exit_window(samples: tuple[float, ...]) -> ProtonWindow:
    """Split native cells at band boundaries, preserving all other centres.

    The incident endpoint is the last edge. Neither the primary nor the
    reaction operator may extrapolate a half-bin beyond the range table.
    """
    if samples[-1] != PROTON_BAND_EDGES_MEV[-1]:
        raise ValueError("Proton source and exit upper bounds must agree.")
    return _window(samples, PROTON_BAND_EDGES_MEV)


GCR_EXIT = _exit_window(DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV)
SEP_EXIT = _exit_window(DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV)
