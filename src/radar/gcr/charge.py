"""Charge-resolved input to Appendix Zh for ions present in Table V.3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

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
        # GOST main starts at 10 MeV/n; NEK and AKL cover the full grid.
        # Do not recover a weak component by subtracting two rounded totals.
        offset = len(ion.total.x) - len(ion.main.x)
        main = (0.0,) * offset + ion.main.y
        return cls(tuple(a + b for a, b in zip(main, ion.nek.y, strict=True)), ion.akl.y)


@dataclass(frozen=True, kw_only=True)
class _MixedChargeProduct(SpectrumProduct):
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
    """Share one history among the three differential statistics of each AKL ion."""

    symbol = ions[0].symbol
    if symbol not in AKL_MASS_NUMBERS:
        return products
    bins = tuple(_ChargeBin.from_ion(ion) for ion in ions)
    return tuple(
        _MixedChargeProduct(
            product.kind, product.spectrum, product.label, bins=bins,
            bin_seconds=bin_seconds, symbol=symbol, grid=ions[0].total.x,
        ) if product.spectrum.quantity in (
            SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
            SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
            SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        ) else product
        for product in products
    )


def gcr_akl_mass_to_charge(product: SpectrumProduct) -> float | None:
    """A/q for the separate AKL branch; reject a total stripped of its history."""

    if isinstance(product, _MixedChargeProduct):
        return float(AKL_MASS_NUMBERS[product.symbol])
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
    if not isinstance(product, _MixedChargeProduct):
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
