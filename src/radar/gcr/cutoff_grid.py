"""Plan local energy refinement; never substitute pilot values for spectra."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from radar.core.display_units import seconds_for_mission_years
from radar.core.project import OrbitConfig
from radar.gcr.charge import AKL_MASS_NUMBERS
from radar.gcr.components import OST_AKL_GAMMA_BASE
from radar.gcr.monthly import charged_rates
from radar.gcr.parameters import GcrIonParameters, get_ost_akl_parameters, get_ost_nek_parameter
from radar.gcr.source_spectra import _akl_values, akl_effective_years
from radar.geomagnetic.ost_mission import monthly_access
from radar.geomagnetic.rigidity import RigidityGrid
from radar.physics.ost_rigidity import OST_PROTON_REST_ENERGY_MEV
from radar.solar_activity.model import MissionSolarActivity

Array = NDArray[np.float64]
Pilot = tuple[Array, Array]

# Covers the mission source window at its low end and extends beyond full
# access. These interpolants are used only for choosing extra abscissae.
_PILOT = RigidityGrid(tuple(np.geomspace(0.01, 32., 16385).tolist()))


@lru_cache(maxsize=4)
def _pilot(orbit: OrbitConfig, kp: int, months: int) -> Pilot:
    access = monthly_access(
        orbit, _PILOT, duration_s=seconds_for_mission_years(months // 12),
        months=months, kp=kp,
    )
    return np.asarray(_PILOT.values_gv), access


@lru_cache(maxsize=12)
def _fractions(n: int) -> Array:
    t: Array = np.sin(np.linspace(0., np.pi / 2, n + 1)) ** 2
    return t


def _access(e: Array, ratio: float, pilot: Pilot) -> Array:
    rigidity, monthly = pilot
    r = ratio * np.sqrt(e * (e + 2 * OST_PROTON_REST_ENERGY_MEV)) / 1000
    return np.array([np.interp(r, rigidity, curve) for curve in monthly])


def _panels(y: Array) -> NDArray[np.int64]:
    # Test each month before reduction: the maximum need not come from
    # the month with the greatest access.
    area = ((y[:, :, :-1] + y[:, :, 1:]) * np.diff(_fractions(4))).sum(axis=2)
    gap = np.abs(y[:, :, 0] + y[:, :, -1] - area).max(axis=0)
    scale = area.max(axis=0)
    # Large gap at first opening: the support may be confined to a tiny
    # fraction of the interval. These are selection thresholds, not error bounds.
    narrow = (gap > 3 * scale) & (y[:, :, 0].max(axis=0) == 0)
    return np.select(
        [narrow, gap > .2 * scale, gap > .02 * scale, gap > .004 * scale],
        [512, 128, 16, 8], default=1,
    )


def _switches(
    ion: GcrIonParameters, nodes: tuple[float, ...], solar: MissionSolarActivity,
    normal: Array, single: Array | None,
) -> NDArray[np.bool_]:
    # A maximum of two crossing monthly spectra is not their common chord.
    # Measure the midpoint gap of the upper envelope of the endpoint chords.
    rates = charged_rates(solar, nodes, ion) * normal
    if single is not None:
        params = get_ost_akl_parameters()[ion.symbol]
        rates += single * np.array([
            _akl_values(energy_grid_mev_per_nucleon=nodes, parameters=params,
                        effective_years=akl_effective_years(m.years_from_cycle_start))
            for m in solar.months
        ])
    top = rates.max(axis=0)
    chord = top[:-1] + top[1:]
    switches: NDArray[np.bool_] = (rates[:, :-1] + rates[:, 1:]).max(axis=0) < .996 * chord
    return switches


def _endpoints(values: Array) -> Array:
    return np.column_stack((values[:, :, 0], values[:, -1, -1]))


@dataclass(frozen=True)
class CutoffGrid:
    orbit: OrbitConfig
    kp: int

    def refine(
        self, ion: GcrIonParameters, nodes: tuple[float, ...], solar: MissionSolarActivity,
        *, compact: bool = False,
    ) -> tuple[float, ...]:
        """Union with annual brackets; re-evaluation is left to the source pipeline."""
        pilot = _pilot(self.orbit, self.kp, solar.mission_month_count)
        x = np.asarray(nodes)
        e = x[:-1, None] + np.diff(x)[:, None] * _fractions(4)
        normal = _access(e, ion.mass_to_charge, pilot)
        counts = _panels(normal)
        single = None
        if ion.symbol in AKL_MASS_NUMBERS:
            single = _access(e, AKL_MASS_NUMBERS[ion.symbol], pilot)
            # When only AKL can enter, its exponential slope matters even
            # with constant access. Factor out the (possibly tiny) left value.
            weight = np.exp(-OST_AKL_GAMMA_BASE * (e - e[:, :1]))
            isolated = normal[:, :, 0].max(axis=0) == 0
            slope = np.minimum(64, _panels(single * weight))
            counts[isolated] = np.maximum(counts[isolated], slope[isolated])
            counts = np.maximum(counts, _panels(single))
        nek = get_ost_nek_parameter(ion.z)
        if nek is not None and nek.ac:
            switches = _switches(
                ion, nodes, solar, _endpoints(normal),
                None if single is None else _endpoints(single),
            )
            counts[switches] = np.maximum(counts[switches], 4)
        if compact and ion.symbol != "H":
            # Keep H independent of the roster (GL4), and preserve narrow
            # openings and isolated exponential tails at their full resolution.
            counts[(counts == 8) | (counts == 16)] //= 2
        extra = [
            a + (b - a) * _fractions(int(n))[1:-1]
            for a, b, n in zip(x[:-1], x[1:], counts) if n > 1
        ]
        if not extra:
            return nodes
        return tuple(np.unique(np.concatenate([x, *extra])).tolist())
