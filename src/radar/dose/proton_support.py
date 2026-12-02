"""Support of a silicon electronic stopping table for a shielded proton fluence.

This diagnostic is not a dose component. It does not supply a stopping value
for an unsupported energy, or qualify the input proton transport or the data.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite

from radar.core.products import SpectrumProduct
from radar.core.types import SpectrumOrdinateBasis
from radar.dose.constants import MEV_PER_MG_TO_MEV_PER_G, MEV_TO_RAD
from radar.dose.proton import _electronic_let_at_energy, _validate_proton_dose_product
from radar.shielding.proton_si_let import ProtonSiLetTable


@dataclass(frozen=True)
class ProtonDoseSupport:
    """Finite represented histogram only; fluences in cm^-2, bounds in MeV."""

    table_domain_mev: tuple[float, float]
    integration_window_mev: tuple[float, float]
    spectrum_domain_mev: tuple[float, float]
    positive_domain_mev: tuple[float, float] | None
    positive_center_domain_mev: tuple[float, float] | None
    positive_bins: int
    positive_centers_outside: int
    positive_bins_partly_covered: int
    positive_bins_wholly_outside: int
    fluence_total_cm2: float
    fluence_below_cm2: float
    fluence_covered_cm2: float
    fluence_above_cm2: float
    covered_dose_rad: float | None

    @property
    def has_uncovered_positive_fluence(self) -> bool:
        # Inspect positive bin overlap, not a division by total fluence nor
        # a weighted integral that could round to zero for a very small tail.
        return bool(self.positive_bins_partly_covered or self.positive_bins_wholly_outside)


def assess_proton_dose_support(
    product: SpectrumProduct,
    *,
    table: ProtonSiLetTable,
    window_mev: tuple[float, float] | None = None,
) -> ProtonDoseSupport:
    """Audit the dose operator on one supplied table and an optional common window.

    Only explicit BIN_AVERAGE widths are eligible. Original bin-average density
    is held constant over each overlap. For dose, use the historical centre
    when it lies in the retained fragment; otherwise its midpoint. Clipping is
    separate from release/production and does not renormalize the result.
    Passing the same supported window to two calls gives identical spectral
    weights and lookup energies. The three fluence partitions are relative to
    this window, not to the putative energy domain of the physical environment.
    """
    _validate_proton_dose_product(product)
    spectrum = product.spectrum
    edges = spectrum.bin_edges
    if spectrum.ordinate_basis is not SpectrumOrdinateBasis.BIN_AVERAGE or edges is None:
        raise ValueError("Dose support accounting requires explicit BIN_AVERAGE edges.")
    if edges[0] < 0:
        raise ValueError("Kinetic-energy bins must be nonnegative.")
    table_domain = (table.energy_mev[0], table.energy_mev[-1])
    low, high = table_domain if window_mev is None else window_mev
    if not (isfinite(low) and isfinite(high) and table_domain[0] <= low < high <= table_domain[1]):
        raise ValueError("The diagnostic energy window must lie within the table support.")

    total: list[float] = []
    below: list[float] = []
    above: list[float] = []
    covered: list[float] = []
    deposition: list[float] = []
    first_positive = last_positive = None
    outside_centres = partial = wholly_outside = 0
    for i, (a, c, b, d) in enumerate(
        zip(edges[:-1], spectrum.x, edges[1:], spectrum.y, strict=True)
    ):
        if d == 0:
            continue
        if first_positive is None:
            first_positive = i
        last_positive = i
        total.append(d * (b - a))
        below.append(d * max(0.0, min(b, low) - a))
        above.append(d * max(0.0, b - max(a, high)))
        if not low <= c <= high:
            outside_centres += 1
        left, right = max(a, low), min(b, high)
        if left >= right:  # touching at a table endpoint has measure zero
            wholly_outside += 1
            continue
        if a < low or b > high:
            partial += 1
        node = c if left <= c <= right else left + (right - left) * 0.5
        covered.append(d * (right - left))
        deposition.append(
            d * _electronic_let_at_energy(table=table, energy_mev=node) * (right - left)
        )

    positive_edges = positive_centers = None
    if first_positive is not None and last_positive is not None:
        positive_edges = (edges[first_positive], edges[last_positive + 1])
        positive_centers = (spectrum.x[first_positive], spectrum.x[last_positive])
    try:
        sums = tuple(fsum(parts) for parts in (total, below, covered, above, deposition))
    except OverflowError as exc:
        raise ValueError("Non-finite dose-support integral.") from exc
    rad = sums[-1] * MEV_PER_MG_TO_MEV_PER_G * MEV_TO_RAD
    if not all(map(isfinite, (*sums, rad))):
        raise ValueError("Non-finite dose-support integral.")
    # Distinguish an all-zero represented spectrum from no covered positive bins.
    return ProtonDoseSupport(
        table_domain_mev=table_domain,
        integration_window_mev=(low, high),
        spectrum_domain_mev=(edges[0], edges[-1]),
        positive_domain_mev=positive_edges,
        positive_center_domain_mev=positive_centers,
        positive_bins=len(total),
        positive_centers_outside=outside_centres,
        positive_bins_partly_covered=partial,
        positive_bins_wholly_outside=wholly_outside,
        fluence_total_cm2=sums[0],
        fluence_below_cm2=sums[1],
        fluence_covered_cm2=sums[2],
        fluence_above_cm2=sums[3],
        covered_dose_rad=rad if covered or not total else None,
    )
