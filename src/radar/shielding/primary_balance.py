"""CSDA count ledger over the declared incident spectrum, before nuclear losses."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import fsum, isclose
from typing import Protocol

from radar.core.spectra import Spectrum1D
from radar.core.spectrum_ops import integrate_linear_point_samples


class _Ranges(Protocol):
    @property
    def energy_mev(self) -> tuple[float, ...]: ...

    @property
    def range_g_cm2(self) -> tuple[float, ...]: ...

    def energy_at_range(self, value: float, /) -> float: ...

    def range_at_energy(self, value: float, /) -> float: ...


def source_count(source: Spectrum1D, a: float, b: float) -> float:
    if b <= a:
        return 0.0
    if source.bin_edges is not None:
        return source.integral_over_bins(a, b)
    return integrate_linear_point_samples(spectrum=source, lo_mev=a, hi_mev=b)


def primary_balance(
    source: Spectrum1D,
    table: _Ranges,
    d: float,
    edges: tuple[float, ...],
    density: Sequence[float],
    *,
    integrate: Callable[[float, float], float] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Independently project the whole window, retaining the original bin widths.

    The ledger partitions only *represented input*, never estimates flux beyond it.
    Below the minimum residual range a particle is not necessarily stopped.
    """
    domain = source.bin_edges or source.x
    a, b = domain[0], domain[-1]
    emin, emax = table.energy_mev[0], table.energy_mev[-1]
    rmin, rmax = table.range_g_cm2[0], table.range_g_cm2[-1]

    def count(lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return source_count(source, lo, hi) if integrate is None else integrate(lo, hi)

    def back(r: float) -> float:
        return min(b, max(a, table.energy_at_range(min(rmax, max(r, rmin)))))

    def mapped(edge: float) -> float:
        return back(table.range_at_energy(min(emax, max(emin, edge))) + d)

    left, right = min(b, max(a, emin)), max(a, min(b, emax))
    stopped, floor = back(d), back(d + rmin)
    lo, hi = mapped(edges[0]), mapped(edges[-1])
    represented = fsum(v * (y - x) for v, x, y in zip(density, edges[:-1], edges[1:], strict=True))
    parts = {
        "outside_table": count(a, left) + count(right, b),
        "stopped": count(left, stopped),
        "below_range_floor": count(stopped, floor),
        "below_window": count(floor, lo),
        "in_window": represented,
        "above_window": count(hi, right),
    }
    incoming = count(a, b)
    if not isclose(fsum(parts.values()), incoming, rel_tol=1e-10):
        raise ArithmeticError("CSDA primary particle balance failed.")
    # A missing preimage is not a measured zero. Coordinates are in the
    # published exit grid, not the incoming spectrum.
    window = "none"
    if lo < hi:

        def forward(e: float) -> float:
            return table.energy_at_range(max(rmin, table.range_at_energy(e) - d))

        window = f"{max(edges[0], forward(lo)):.17g}..{min(edges[-1], forward(hi)):.17g}"
    return (
        ("csda_supported_exit_mev", window),
        ("csda_input", str(incoming)),
        *((f"csda_{name}", str(value)) for name, value in parts.items()),
    )
