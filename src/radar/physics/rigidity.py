"""Magnetic rigidity conversions."""

from __future__ import annotations

from math import isfinite, sqrt

from radar.physics.particles import PROTON_CHARGE_NUMBER, PROTON_REST_ENERGY_MEV


def proton_kinetic_energy_to_rigidity_gv(kinetic_energy_mev: float) -> float:
    """Convert proton kinetic energy in MeV to magnetic rigidity in GV."""

    if not isfinite(kinetic_energy_mev):
        msg = "Proton kinetic energy must be finite."
        raise ValueError(msg)

    if kinetic_energy_mev < 0.0:
        msg = "Proton kinetic energy must be non-negative."
        raise ValueError(msg)

    momentum_mev_c = sqrt(
        kinetic_energy_mev**2
        + 2.0 * kinetic_energy_mev * PROTON_REST_ENERGY_MEV
    )

    return momentum_mev_c / (1000.0 * PROTON_CHARGE_NUMBER)



def ion_kinetic_energy_per_nucleon_to_rigidity_gv(
    kinetic_energy_mev_per_nucleon: float,
    mass_to_charge: float,
    *,
    rest_energy_mev: float = PROTON_REST_ENERGY_MEV,
) -> float:
    """Convert ion kinetic energy per nucleon to magnetic rigidity in GV.

    Use A/q with the incident ionic charge in units of e. Only a fully
    stripped ion has q=Z; a proton has A/q=1.
    """

    if not isfinite(kinetic_energy_mev_per_nucleon):
        msg = "Ion kinetic energy per nucleon must be finite."
        raise ValueError(msg)

    if kinetic_energy_mev_per_nucleon < 0.0:
        msg = "Ion kinetic energy per nucleon must be non-negative."
        raise ValueError(msg)

    if not isfinite(mass_to_charge):
        msg = "Ion mass-to-charge ratio must be finite."
        raise ValueError(msg)

    if mass_to_charge <= 0.0:
        msg = "Ion mass-to-charge ratio must be positive."
        raise ValueError(msg)

    if not isfinite(rest_energy_mev) or rest_energy_mev <= 0.0:
        raise ValueError("Rest energy per nucleon must be positive and finite.")

    momentum_mev_c_per_nucleon = sqrt(
        kinetic_energy_mev_per_nucleon**2
        + 2.0 * kinetic_energy_mev_per_nucleon * rest_energy_mev
    )

    return mass_to_charge * momentum_mev_c_per_nucleon / 1000.0


def proton_rigidity_to_kinetic_energy_mev(rigidity_gv: float) -> float:
    """Convert proton magnetic rigidity in GV to kinetic energy in MeV."""

    if not isfinite(rigidity_gv):
        msg = "Proton magnetic rigidity must be finite."
        raise ValueError(msg)

    if rigidity_gv < 0.0:
        msg = "Proton magnetic rigidity must be non-negative."
        raise ValueError(msg)

    momentum_mev_c = 1000.0 * rigidity_gv * PROTON_CHARGE_NUMBER

    return sqrt(momentum_mev_c**2 + PROTON_REST_ENERGY_MEV**2) - PROTON_REST_ENERGY_MEV
