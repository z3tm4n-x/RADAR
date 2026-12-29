"""Low-energy exit intervals for charged particles slowed in aluminium."""

from math import ceil, log10, nextafter


MIN_EXIT_MEV = 0.01
_BINS_PER_DECADE = 20  # Same 0.05-decade step as the SEP proton grid.


def extend_low_edges(edges: tuple[float, ...]) -> tuple[float, ...]:
    """Prepend a common log grid without moving or splitting any old interval."""
    if edges[0] <= MIN_EXIT_MEV:
        return edges
    # Use the same anchor and arithmetic as AP8. A different rounding of
    # shared edges would create spurious one-ulp cells in the proton sum.
    stop = ceil(_BINS_PER_DECADE * log10(edges[0] / 0.1))
    prefix = (0.1 * 10.0 ** (i / _BINS_PER_DECADE) for i in range(1 - _BINS_PER_DECADE, stop))
    # A native log edge can round one float above the same prefix node.
    # No centre fits between adjacent floats. Keep the native edge exactly.
    last_possible_center = nextafter(edges[0], 0.0)
    return (MIN_EXIT_MEV, *(e for e in prefix if e < last_possible_center), *edges)
