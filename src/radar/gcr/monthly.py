"""OST Appendix V: one month-by-energy block at a time, on the ion's own grid."""

from __future__ import annotations

from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray

from radar.core.products import SpectrumProduct
from radar.core.spectra import Spectrum1D
from radar.core.spectrum_ops import mark_spectrum_incomplete
from radar.gcr.charge import _ChargeBin, attach_charge_bins
from radar.gcr.components import OstGcrSolarState, ost_gcr_delay_months
from radar.gcr.kinematics import gcr_rigidity_gv_from_mev_per_nucleon
from radar.gcr.parameters import (
    AklParameters,
    GcrIonParameters,
    get_ost_akl_parameters,
    get_ost_gcr_ion_parameters,
)
from radar.gcr.products import products_from_rates, summarize_akl_times
from radar.gcr.source_spectra import (
    GcrIonSourceSpectra,
    _akl_method_provenance,
    _akl_values,
    _nek_values,
    _ost_omni_node,
    akl_effective_years,
)
from radar.solar_activity.model import MissionSolarActivity

OST_GCR_TAU_WOLF_LAG_MONTHS: Final[float] = 16.0


@lru_cache(maxsize=65536, typed=True)
def energy_delay(
    energy: float,
    ratio: float,
    wolf_for_tau: float,
    wolf_min: float,
    wolf_max: float,
    cycle_number: int,
) -> float:
    """Same scalar predicate for grid discovery, individual nodes and monthly blocks."""
    rigidity = gcr_rigidity_gv_from_mev_per_nucleon(
        kinetic_energy_mev_per_nucleon=energy,
        mass_to_charge=ratio,
    )
    return ost_gcr_delay_months(
        rigidity_gv=rigidity,
        wolf_for_tau=wolf_for_tau,
        wolf_min=wolf_min,
        wolf_max=wolf_max,
        cycle_number=cycle_number,
    )


def lagged_wolves(
    solar: MissionSolarActivity,
    grid: tuple[float, ...],
    ratio: float,
) -> NDArray[np.float64]:
    """Reuse delays, not calendar coordinates: adjacent energies can straddle a jump."""
    delays: dict[tuple[int, float], NDArray[np.float64]] = {}
    shifted = np.empty((len(solar.months), len(grid)), dtype=np.float64)
    low, high = solar.wolf_min, solar.wolf_max
    for month, point in enumerate(solar.months):
        wolf = solar.wolf_number_at_mission_month_coordinate(
            month + 0.5 - OST_GCR_TAU_WOLF_LAG_MONTHS
        )
        key = point.cycle_number, wolf
        if key not in delays:
            delays[key] = np.array(
                [energy_delay(e, ratio, wolf, low, high, point.cycle_number) for e in grid]
            )
        shifted[month] = month + 0.5 - delays[key]

    # Sample only the actual integer months, including pre-launch history.
    months, index = np.unique(np.floor(shifted), return_inverse=True)
    values = np.array(
        [solar.wolf_number_at_mission_month_coordinate(m) for m in months.tolist()],
        dtype=np.float64,
    )
    return values[index].reshape(shifted.shape)


def _main_rates(
    solar: MissionSolarActivity,
    first: GcrIonSourceSpectra,
    ion: GcrIonParameters,
) -> NDArray[np.float64]:
    grid = first.total.x
    lagged = lagged_wolves(solar, grid, ion.mass_to_charge)
    rates = np.full(lagged.shape, np.nan)
    groups: dict[tuple[int, bool, float], list[int]] = {}
    for month, point in enumerate(solar.months):
        key = point.cycle_number, point.after_polarity_reversal, point.wolf_number
        groups.setdefault(key, []).append(month)

    # Evaluate V.1 once for each distinct (energy, current state, delayed W).
    # Keep scalar powers/exp at these nodes, including both sides of each guard.
    for (cycle, reversed_field, current), rows in groups.items():
        block = lagged[rows]
        for wolf in np.unique(block).tolist():
            state = OstGcrSolarState(
                wolf_current=current,
                wolf_lagged=wolf,
                cycle_number=cycle,
                after_polarity_reversal=reversed_field,
                wolf_min=solar.wolf_min,
                wolf_max=solar.wolf_max,
            )
            local_rows, cols = np.nonzero(block == wolf)
            nodes, inverse = np.unique(cols, return_inverse=True)
            values = np.array(
                [
                    first.main.y[j]
                    if rows[0] == 0 and lagged[0, j] == wolf
                    else _ost_omni_node(grid[j], ion, state)
                    for j in nodes.tolist()
                ]
            )
            rates[np.asarray(rows)[local_rows], cols] = values[inverse]
    return rates


def _nek_rates(solar: MissionSolarActivity, first: GcrIonSourceSpectra) -> NDArray[np.float64]:
    nek = {solar.months[0].wolf_number: first.nek.y}
    for point in solar.months[1:]:
        if point.wolf_number not in nek:
            nek[point.wolf_number] = _nek_values(
                energy_grid_mev_per_nucleon=first.total.x,
                z=first.z,
                wolf_number=point.wolf_number,
            )
    return np.asarray([nek[point.wolf_number] for point in solar.months])


def _akl_rates(
    solar: MissionSolarActivity,
    first: GcrIonSourceSpectra,
    akl: AklParameters,
) -> tuple[tuple[tuple[float, ...], ...], Spectrum1D]:
    """Only AKL can change the OST source's status and provenance after launch."""
    cache = {akl_effective_years(solar.months[0].years_from_cycle_start): first.akl.y}
    rows = []
    metadata = []
    reasons: dict[str, None] = {}
    for point in solar.months:
        years = point.years_from_cycle_start
        effective = akl_effective_years(years)
        if effective not in cache:
            cache[effective] = _akl_values(
                energy_grid_mev_per_nucleon=first.total.x,
                parameters=akl,
                effective_years=effective,
            )
        rows.append(cache[effective])
        extra, fields = _akl_method_provenance(
            parameters=akl,
            years_from_cycle_start=years,
            effective_years=effective,
        )
        reasons.update(dict.fromkeys(extra))
        metadata.append(dict(fields))
    reference = summarize_akl_times(first.total, metadata)
    if reasons:
        reference = mark_spectrum_incomplete(reference, *reasons)
    return tuple(rows), reference


def ost_monthly_products(
    solar: MissionSolarActivity,
    first: GcrIonSourceSpectra,
    upper_bound: float,
) -> tuple[SpectrumProduct, ...]:
    """Keep separate charges for orbital access; sum simultaneous rates outside."""
    ion = get_ost_gcr_ion_parameters()[first.symbol]
    charged = _main_rates(solar, first, ion) + _nek_rates(solar, first)
    if not np.all(np.isfinite(charged)) or np.any(charged < 0):
        raise ValueError(f"Invalid monthly GCR rates for {first.symbol}.")
    akl = get_ost_akl_parameters().get(first.symbol)
    if akl is None:
        reference = first.total
        bins = tuple(_ChargeBin(tuple(row), ()) for row in charged.tolist())
        totals = tuple(b.main_and_nek for b in bins)
    else:
        anomalous, reference = _akl_rates(solar, first, akl)
        bins = tuple(
            _ChargeBin(tuple(row), a) for row, a in zip(charged.tolist(), anomalous, strict=True)
        )
        total = charged + np.asarray(anomalous)
        if not np.all(np.isfinite(total)) or np.any(total < charged):
            raise ValueError(f"Invalid monthly AKL rates for {first.symbol}.")
        totals = tuple(map(tuple, total.tolist()))
    duration = solar.month_duration_seconds
    result = products_from_rates(
        reference=reference,
        rates=totals,
        durations=(duration,) * len(solar.months),
        upper_energy_bound=upper_bound,
    )
    return attach_charge_bins(result.products, first, bins, duration)
