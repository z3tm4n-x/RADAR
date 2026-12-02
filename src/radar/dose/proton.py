"""Proton ionizing dose from shielded mission fluence spectra."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log

from radar.core.products import SpectrumProduct
from radar.core.types import Particle, RadiationProductKind, SpectrumOrdinateBasis, SpectrumQuantity
from radar.core.units import Unit
from radar.dose.constants import MEV_PER_MG_TO_MEV_PER_G, MEV_TO_RAD
from radar.dose.inputs import select_proton_dose_inputs
from radar.shielding.proton_si_let import ProtonSiLetTable
from radar.shielding.resources import (
    load_normative_proton_si_let_table,
)

PROTON_SHIELDED_DOSE_MODEL = "proton_shielded_fluence_si_electronic_stopping_dose"


class ProtonDoseDomainError(ValueError):
    """Raised when the Si table cannot support represented positive fluence."""

    energy_mev: float
    minimum_mev: float
    maximum_mev: float

    def __init__(
        self,
        *,
        energy_mev: float,
        minimum_mev: float,
        maximum_mev: float,
        coordinate_kind: str = "quadrature energy",
    ) -> None:
        self.energy_mev = energy_mev
        self.minimum_mev = minimum_mev
        self.maximum_mev = maximum_mev
        super().__init__(
            "proton Si electronic LET dose domain is incomplete: "
            f"{coordinate_kind} {energy_mev:.17g} MeV is outside the "
            f"tabulated support [{minimum_mev:.17g}, {maximum_mev:.17g}] MeV"
        )


@dataclass(frozen=True)
class ProtonDoseResult:
    """Dose contribution calculated from a shielded proton mission fluence."""

    product: SpectrumProduct
    dose_rad: float
    energy_deposition_MeV_per_mg: float
    energy_deposition_MeV_per_g: float
    included_in_total: bool = True
    model: str = PROTON_SHIELDED_DOSE_MODEL


def _log_edges_from_centers(centers: tuple[float, ...]) -> tuple[float, ...]:
    if len(centers) < 2:
        msg = "Proton dose calculation requires at least two energy centers."
        raise ValueError(msg)

    if any(center <= 0.0 for center in centers):
        msg = "Proton energy centers must be positive."
        raise ValueError(msg)

    if any(right <= left for left, right in zip(centers, centers[1:])):
        msg = "Proton energy centers must be strictly increasing."
        raise ValueError(msg)

    log_centers = tuple(log(center) for center in centers)
    edges: list[float] = [0.0] * (len(centers) + 1)

    for index in range(1, len(centers)):
        edges[index] = exp(0.5 * (log_centers[index - 1] + log_centers[index]))

    edges[0] = exp(log_centers[0] - 0.5 * (log_centers[1] - log_centers[0]))
    edges[-1] = exp(log_centers[-1] + 0.5 * (log_centers[-1] - log_centers[-2]))

    return tuple(edges)


def _interpolate_linear_strict(
    *,
    x: float,
    xp: tuple[float, ...],
    fp: tuple[float, ...],
    quantity: str,
) -> float:
    if not isfinite(x):
        msg = f"{quantity} interpolation coordinate must be finite."
        raise ValueError(msg)

    if x < xp[0] or x > xp[-1]:
        msg = f"{quantity} interpolation coordinate is outside the tabulated range."
        raise ValueError(msg)

    if x == xp[0]:
        return fp[0]

    if x == xp[-1]:
        return fp[-1]

    for index in range(len(xp) - 1):
        left_x = xp[index]
        right_x = xp[index + 1]

        if left_x <= x <= right_x:
            fraction = (x - left_x) / (right_x - left_x)
            return fp[index] + fraction * (fp[index + 1] - fp[index])

    msg = f"Could not interpolate {quantity}."
    raise ValueError(msg)


def _electronic_let_at_energy(
    *,
    table: ProtonSiLetTable,
    energy_mev: float,
) -> float:
    if energy_mev < table.energy_mev[0] or energy_mev > table.energy_mev[-1]:
        raise ProtonDoseDomainError(
            energy_mev=energy_mev,
            minimum_mev=table.energy_mev[0],
            maximum_mev=table.energy_mev[-1],
        )
    return _interpolate_linear_strict(
        x=energy_mev,
        xp=table.energy_mev,
        fp=table.let_electronic_mev_cm2_mg,
        quantity="proton Si electronic LET",
    )


def _validate_proton_dose_product(product: SpectrumProduct) -> None:
    spectrum = product.spectrum

    if select_proton_dose_inputs((product,)) != (product,):
        msg = (
            "Proton dose requires an ERB/SEP/GCR proton mission fluence "
            "spectrum behind aluminium shielding."
        )
        raise ValueError(msg)

    if product.kind is not RadiationProductKind.MISSION_FLUENCE:
        msg = "Proton dose requires a mission fluence product."
        raise ValueError(msg)

    if spectrum.quantity is not SpectrumQuantity.DIFFERENTIAL_FLUENCE:
        msg = "Proton dose requires a differential fluence spectrum."
        raise ValueError(msg)

    if spectrum.particle is not Particle.PROTON:
        msg = "Proton dose requires a proton spectrum."
        raise ValueError(msg)

    if spectrum.x_unit is not Unit.MEV:
        msg = "Proton dose requires an energy grid in MeV."
        raise ValueError(msg)

    if spectrum.y_unit is not Unit.DIFFERENTIAL_FLUENCE:
        msg = "Proton dose requires differential fluence y unit."
        raise ValueError(msg)

    if len(spectrum.x) < 2 and spectrum.bin_edges is None:
        msg = "Proton dose requires at least two energy points."
        raise ValueError(msg)


def integrate_proton_energy_deposition_MeV_per_mg(
    *,
    product: SpectrumProduct,
    table: ProtonSiLetTable,
) -> float:
    """Return the centre-rule integral of Phi(E) * S_e,Si(E) in MeV/mg.

    Explicit bin averages represent fluence throughout the bin: supporting a
    positive centre alone is not sufficient. For legacy point samples retain
    the previous node quadrature (its implicit widths are not physical bins).
    """

    _validate_proton_dose_product(product)

    spectrum = product.spectrum
    edges = spectrum.bin_edges or _log_edges_from_centers(spectrum.x)
    minimum, maximum = table.energy_mev[0], table.energy_mev[-1]
    terms: list[float] = []
    for left, center, right, density in zip(
        edges[:-1], spectrum.x, edges[1:], spectrum.y, strict=True,
    ):
        if density == 0:
            continue
        if spectrum.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE:
            if left < minimum or right > maximum:
                raise ProtonDoseDomainError(
                    energy_mev=left if left < minimum else right,
                    minimum_mev=minimum, maximum_mev=maximum,
                    coordinate_kind="positive-fluence bin edge",
                )
        terms.append(density * _electronic_let_at_energy(table=table, energy_mev=center)
                     * (right - left))
    return sum(terms)


def calculate_proton_dose_from_shielded_fluence(
    product: SpectrumProduct,
    *,
    table: ProtonSiLetTable | None = None,
) -> ProtonDoseResult:
    """Calculate accumulated proton dose from shielded mission fluence."""

    proton_si_let = table or load_normative_proton_si_let_table()
    energy_deposition_MeV_per_mg = integrate_proton_energy_deposition_MeV_per_mg(
        product=product,
        table=proton_si_let,
    )
    energy_deposition_MeV_per_g = (
        energy_deposition_MeV_per_mg * MEV_PER_MG_TO_MEV_PER_G
    )
    dose_rad = energy_deposition_MeV_per_g * MEV_TO_RAD

    return ProtonDoseResult(
        product=product,
        dose_rad=dose_rad,
        energy_deposition_MeV_per_mg=energy_deposition_MeV_per_mg,
        energy_deposition_MeV_per_g=energy_deposition_MeV_per_g,
        included_in_total=True,
    )


__all__ = [
    "PROTON_SHIELDED_DOSE_MODEL",
    "ProtonDoseDomainError",
    "ProtonDoseResult",
    "calculate_proton_dose_from_shielded_fluence",
    "integrate_proton_energy_deposition_MeV_per_mg",
]
