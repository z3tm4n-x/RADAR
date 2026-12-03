"""Diagnostic only: apply secondary MT3 survival to its supported part of an exit bin.

The transport kernel integrates *counts* over mapped birth intervals. Splitting
one interval must not renormalize its density by a new output width. The caller
sums the subinterval counts into the original bin before dividing by its width.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_al_secondary import (
    SecondaryProtonKernel,
    _SecondaryExitMapping,
    _birth_energy_for_output,
    _exit_energy_for_birth,
)
from radar.shielding.proton_al_survival import Al27NonelasticCrossSectionTable
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)


@dataclass(frozen=True)
class ProtonTransportTables:
    """Only these resources participate in the proton-in-aluminium diagnostic."""

    proton_al_range: ProtonAlRangeEnergyTable
    secondary_proton_kernel: SecondaryProtonKernel

    @classmethod
    def load(cls) -> ProtonTransportTables:
        return cls(load_normative_proton_al_range_table(), load_normative_secondary_proton_kernel())


def split_mt3_mapping(
    m: _SecondaryExitMapping,
    stop: ProtonAlRangeEnergyTable,
    xs: Al27NonelasticCrossSectionTable,
) -> tuple[_SecondaryExitMapping, ...]:
    """Partition on E_exit=min(MT3) and E_birth=max(MT3), in coupled coordinates."""
    support = xs.incident_energy_support
    if support is None:
        raise ValueError("An explicit MT3 support interval is required.")
    emin, emax = support.minimum_mev, support.maximum_mev
    xlo, xhi, blo, bhi = (
        m.output_lower_mev,
        m.output_upper_mev,
        m.birth_lower_mev,
        m.birth_upper_mev,
    )
    if (
        not all(isfinite(x) for x in (xlo, xhi, blo, bhi, m.residual_thickness_g_cm2))
        or not 0 < xlo < xhi
        or not 0 < blo < bhi
        or m.residual_thickness_g_cm2 < 0
    ):
        raise ValueError("Invalid output/birth geometry.")
    if xlo >= emin and bhi <= emax:
        return (m if m.attenuation_supported else replace(m, attenuation_supported=True),)
    cuts = [(xlo, blo), (xhi, bhi)]
    if xlo < emin < xhi:
        birth = _birth_energy_for_output(
            output_energy_mev=emin, residual_thickness_g_cm2=m.residual_thickness_g_cm2, table=stop
        )
        if birth is None:
            raise ValueError("MT3 lower boundary outside available range mapping.")
        cuts.append((emin, birth))
    if blo < emax < bhi:
        exit_e = _exit_energy_for_birth(
            birth_energy_mev=emax,
            residual_thickness_g_cm2=m.residual_thickness_g_cm2,
            stopping_table=stop,
        )
        cuts.append(
            (exit_e, emax)
        )  # Pin the physical endpoint exactly on the tabulated origin axis.
    cuts = sorted(set(cuts))
    if cuts[0] != (xlo, blo) or cuts[-1] != (xhi, bhi):
        raise ValueError("MT3 boundary no longer lies in its parent interval.")
    pieces = []
    for (x1, b1), (x2, b2) in zip(cuts, cuts[1:]):
        if not (x2 > x1 and b2 > b1):
            raise ValueError("Numerically degenerate boundary split.")
        pieces.append(
            replace(
                m,
                output_width_mev=x2 - x1,
                output_lower_mev=x1,
                output_upper_mev=x2,
                birth_lower_mev=b1,
                birth_upper_mev=b2,
                attenuation_energies_mev=(x1, x2, b1, b2),
                attenuation_supported=x1 >= emin and b2 <= emax,
            )
        )
    return tuple(pieces)
