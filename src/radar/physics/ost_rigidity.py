"""OST 134-1044 V.2, V.3 and Zh.2: use the same model mass on both sides of ψ(R)."""

from typing import Final

from radar.physics.rigidity import ion_kinetic_energy_per_nucleon_to_rigidity_gv as _rigidity

# Published model parameter, not a change to the physical proton mass.
OST_PROTON_REST_ENERGY_MEV: Final = 938.0


def ion_kinetic_energy_per_nucleon_to_rigidity_gv(
    kinetic_energy_mev_per_nucleon: float, mass_to_charge: float,
) -> float:
    """Return rigidity in GV for the incident A/q, including singly charged AKL."""
    return _rigidity(
        kinetic_energy_mev_per_nucleon, mass_to_charge,
        rest_energy_mev=OST_PROTON_REST_ENERGY_MEV,
    )


def proton_kinetic_energy_to_rigidity_gv(kinetic_energy_mev: float) -> float:
    """Protons use exactly the same map with A/q = 1."""
    return ion_kinetic_energy_per_nucleon_to_rigidity_gv(kinetic_energy_mev, 1.0)
