"""Exit intervals for point-sampled and binned proton sources."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from radar.core.constants import (
    DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV,
    PROTON_BAND_EDGES_MEV,
)
from radar.shielding.output_grid import extend_low_edges
from radar.shielding.proton_al import ProtonAlRangeEnergyTable, log_bin_edges_from_centers


@dataclass(frozen=True)
class ProtonWindow:
    centers: tuple[float, ...]
    edges: tuple[float, ...]


def _window(
    samples: tuple[float, ...], native: tuple[float, ...], edges: tuple[float, ...],
) -> ProtonWindow:
    unchanged = {(a, b): x for a, b, x in zip(native, native[1:], samples)}
    centers = tuple(unchanged.get((a, b), sqrt(a * b)) for a, b in zip(edges, edges[1:]))
    return ProtonWindow(centers, edges)


def native_exit_window(
    centers: tuple[float, ...], edges: tuple[float, ...] | None = None,
) -> ProtonWindow:
    """Keep the original bins, using declared AP8 boundaries when present."""
    native = edges or log_bin_edges_from_centers(centers)
    return _window(centers, native, extend_low_edges(native))


def split_ap9_edges(
    edges: tuple[float, ...], table: ProtonAlRangeEnergyTable, depth: float,
) -> tuple[float, ...]:
    """Split at the primary cutoff, preserving the secondary and archive domains."""
    remaining = table.range_at_energy(edges[-1]) - depth
    if depth > 0 and remaining > table.range_g_cm2[0]:
        cutoff = table.energy_at_range(remaining)
        if edges[0] < cutoff < edges[-1]:
            return tuple(sorted({*edges, cutoff}))
    return edges


def ap9_exit_window(
    samples: tuple[float, ...], table: ProtonAlRangeEnergyTable, depth: float,
) -> ProtonWindow:
    """The last AP9 sample is an endpoint, not the centre of an extra half-bin."""
    native = log_bin_edges_from_centers(samples)
    edges = extend_low_edges((*native[:-1], samples[-1]))
    return _window(samples, native, split_ap9_edges(edges, table, depth))


def _exit_window(samples: tuple[float, ...]) -> ProtonWindow:
    """Split native cells at band boundaries, preserving all other centres.

    The incident endpoint is the last edge. Neither the primary nor the
    reaction operator may extrapolate a half-bin beyond the range table.
    """
    if samples[-1] != PROTON_BAND_EDGES_MEV[-1]:
        raise ValueError("Proton source and exit upper bounds must agree.")
    native = log_bin_edges_from_centers(samples)
    edges = extend_low_edges((*native[:-1], samples[-1]))
    return _window(samples, native, tuple(sorted({*edges, *PROTON_BAND_EDGES_MEV})))


GCR_EXIT = _exit_window(DEFAULT_GCR_PROTON_PIPELINE_ENERGY_GRID_MEV)
SEP_EXIT = _exit_window(DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV)
