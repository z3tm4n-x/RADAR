"""Time-resolved input to Appendix Zh, with separate charges for Table V.3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from radar.core.products import SpectrumProduct
from radar.core.types import SpectrumQuantity
from radar.gcr.source_spectra import GCR_AKL_COMPONENT, GCR_TOTAL_COMPONENT, GcrIonSourceSpectra

# Engineering representative mass numbers for the incident +1 component only.
# Do not round the tabulated source A/Z or change the ion used in material.
AKL_MASS_NUMBERS: Final = {"He": 4, "C": 12, "N": 14, "O": 16, "Ne": 20, "Ar": 40}
AKL_CHARGE_POLICY: Final = "engineering_incident_q_plus_one_v1"


@dataclass(frozen=True)
class _ChargeBin:
    main_and_nek: tuple[float, ...]
    akl: tuple[float, ...]

    @classmethod
    def from_ion(cls, ion: GcrIonSourceSpectra) -> _ChargeBin:
        if ion.symbol not in AKL_MASS_NUMBERS:
            return cls(ion.total.y, ())
        # GOST main starts at 10 MeV/n; NEK and AKL cover the full grid.
        # Do not recover a weak component by subtracting two rounded totals.
        offset = len(ion.total.x) - len(ion.main.x)
        main = (0.0,) * offset + ion.main.y
        return cls(tuple(a + b for a, b in zip(main, ion.nek.y, strict=True)), ion.akl.y)


@dataclass(frozen=True, kw_only=True)
class TimeResolvedGcrProduct(SpectrumProduct):
    """Keep simultaneous source values until the orbit operator is known."""

    bins: tuple[_ChargeBin, ...] = field(repr=False)
    bin_seconds: float
    symbol: str
    grid: tuple[float, ...] = field(repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        species = self.spectrum.species
        if species is None or species.symbol != self.symbol or self.spectrum.x != self.grid:
            raise ValueError("GCR product and charge history have different ions or grids.")


def retain_charge_history(
    products: tuple[SpectrumProduct, ...],
    ions: tuple[GcrIonSourceSpectra, ...],
    bin_seconds: float,
) -> tuple[SpectrumProduct, ...]:
    """Share one history among the three differential statistics of each species."""

    symbol = ions[0].symbol
    if len(ions) == 1 and symbol not in AKL_MASS_NUMBERS:
        return products
    return attach_charge_bins(
        products, ions[0], tuple(_ChargeBin.from_ion(ion) for ion in ions), bin_seconds,
    )


def attach_charge_bins(
    products: tuple[SpectrumProduct, ...],
    first: GcrIonSourceSpectra,
    bins: tuple[_ChargeBin, ...],
    bin_seconds: float,
) -> tuple[SpectrumProduct, ...]:
    """One immutable charge history for all differential statistics of the ion."""
    return tuple(
        TimeResolvedGcrProduct(
            product.kind, product.spectrum, product.label, bins=bins,
            bin_seconds=bin_seconds, symbol=first.symbol, grid=first.total.x,
        ) if product.spectrum.quantity in (
            SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
            SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
            SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        ) else product
        for product in products
    )


def gcr_akl_mass_to_charge(product: SpectrumProduct) -> float | None:
    """A/q for the separate AKL branch; reject a total stripped of its history."""

    if isinstance(product, TimeResolvedGcrProduct):
        mass = AKL_MASS_NUMBERS.get(product.symbol)
        return float(mass) if mass is not None else None
    for step in product.spectrum.transformation_chain:
        if step.name != "gcr_source_spectrum":
            continue
        params = dict(step.parameters)
        if "ost_akl_conventions_status" not in params:
            continue
        if params.get("component") == GCR_TOTAL_COMPONENT:
            raise ValueError("GCR total with AKL requires simultaneous charge history.")
        if params.get("component") == GCR_AKL_COMPONENT:
            species = product.spectrum.species
            if species is None or species.symbol not in AKL_MASS_NUMBERS:
                raise ValueError("Unknown AKL species for geomagnetic penetration.")
            return float(AKL_MASS_NUMBERS[species.symbol])
    return None


def gcr_values_with_access(
    product: SpectrumProduct,
    main_factors: tuple[float, ...],
    akl_factors: tuple[float, ...] | None = None,
) -> tuple[float, ...]:
    """Apply the two orbit-averaged operators before taking any time maximum."""

    if gcr_akl_mass_to_charge(product) is None:
        return tuple(v * p for v, p in zip(product.spectrum.y, main_factors, strict=True))
    if akl_factors is None:
        raise ValueError("AKL requires its own geomagnetic access factors.")
    if not isinstance(product, TimeResolvedGcrProduct):
        # A standalone AKL spectrum, not a mixed total.
        return tuple(v * p for v, p in zip(product.spectrum.y, akl_factors, strict=True))

    if len(main_factors) != len(product.grid):
        raise ValueError("GCR access factors do not cover the source energy grid.")
    quantity = product.spectrum.quantity
    duration = product.bin_seconds * len(product.bins)
    values = []
    for i, (p, a) in enumerate(zip(main_factors, akl_factors, strict=True)):
        rates = (b.main_and_nek[i] * p + b.akl[i] * a for b in product.bins)
        if quantity is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX:
            values.append(max(rates))
        else:
            fluence = sum(rate * product.bin_seconds for rate in rates)
            if quantity is SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX:
                fluence /= duration
            elif quantity is not SpectrumQuantity.DIFFERENTIAL_FLUENCE:
                raise ValueError("Unexpected mixed-charge GCR statistic.")
            values.append(fluence)
    return tuple(values)



def monthly_values(
    product: TimeResolvedGcrProduct,
    main: NDArray[np.float64],
    akl: NDArray[np.float64] | None,
) -> tuple[float, ...]:
    """Use coincident rates, not products of independently reduced statistics."""
    shape = (len(product.bins), len(product.grid))
    if main.shape != shape or (akl is not None and akl.shape != shape):
        raise ValueError("GCR monthly access and source grids differ.")
    rates = np.asarray([b.main_and_nek for b in product.bins]) * main
    if product.symbol in AKL_MASS_NUMBERS:
        if akl is None:
            raise ValueError("Missing monthly AKL access.")
        rates += np.asarray([b.akl for b in product.bins]) * akl
    quantity = product.spectrum.quantity
    if quantity is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX:
        return tuple(rates.max(axis=0).tolist())
    if quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE:
        return tuple((rates.sum(axis=0) * product.bin_seconds).tolist())
    if quantity is SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX:
        return tuple(rates.mean(axis=0).tolist())
    raise ValueError("Unexpected monthly GCR statistic.")
