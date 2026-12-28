"""Apply geomagnetic penetration to GCR products."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from radar.core.display_units import seconds_for_mission_years

from radar.core.products import SpectrumProduct
from radar.core.project import CalculationConfig
from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.spectrum_ops import (
    derive_spectrum,
    integrate_differential_spectrum_finite_upper_bound,
)
from radar.core.types import Particle, SpectrumQuantity
from radar.core.units import Unit
from radar.geomagnetic.ost_penetration import (
    JointPenetration, build_monthly_ost_penetration, build_ost_penetration_function_for_config,
)
from radar.geomagnetic.penetration import PenetrationFunction
from radar.geomagnetic.rigidity import RigidityGrid
from radar.geomagnetic.spectrum import (
    apply_hze_penetration,
    apply_proton_penetration,
    hze_penetration_factors,
    spectrum_with_access,
)
from radar.gcr.charge import (
    AKL_CHARGE_POLICY, TimeResolvedGcrProduct, gcr_akl_mass_to_charge, gcr_values_with_access,
    monthly_values,
)
from radar.gcr.parameters import get_gost_gcr_ion_parameters
from radar.gcr.products import GCR_FINITE_DOMAIN_INTEGRATION_STEP
from radar.physics.ost_rigidity import (
    ion_kinetic_energy_per_nucleon_to_rigidity_gv,
    proton_kinetic_energy_to_rigidity_gv,
)


@dataclass(frozen=True)
class GcrGeomagneticPenetrationOutput:
    """Output of applying geomagnetic penetration to GCR products."""

    products: tuple[SpectrumProduct, ...]
    penetration: PenetrationFunction
    rigidity_grid: RigidityGrid


_GCR_DIFFERENTIAL_TO_INTEGRAL_QUANTITY: dict[SpectrumQuantity, SpectrumQuantity] = {
    SpectrumQuantity.DIFFERENTIAL_FLUX: SpectrumQuantity.INTEGRAL_FLUX,
    SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX: SpectrumQuantity.MEAN_INTEGRAL_FLUX,
    SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX: SpectrumQuantity.MAXIMUM_INTEGRAL_FLUX,
    SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX: SpectrumQuantity.PEAK_INTEGRAL_FLUX,
    SpectrumQuantity.DIFFERENTIAL_FLUENCE: SpectrumQuantity.INTEGRAL_FLUENCE,
}


def _is_gcr_differential_energy_product(product: SpectrumProduct) -> bool:
    return product.spectrum.quantity in _GCR_DIFFERENTIAL_TO_INTEGRAL_QUANTITY


def _integral_unit_for_quantity(quantity: SpectrumQuantity) -> Unit:
    if quantity is SpectrumQuantity.INTEGRAL_FLUENCE:
        return Unit.INTEGRAL_FLUENCE

    return Unit.INTEGRAL_FLUX


def _integral_label_for_product(product: SpectrumProduct) -> str:
    label = product.label or product.kind.value

    if "fluence" in label:
        return label.replace("fluence", "integral fluence", 1)

    if "flux" in label:
        return label.replace("flux", "integral flux", 1)

    return f"{label} integral"


def _matching_integral_source_product(
    *,
    products: tuple[SpectrumProduct, ...],
    differential_index: int,
    differential_product: SpectrumProduct,
) -> SpectrumProduct | None:
    integral_quantity = _GCR_DIFFERENTIAL_TO_INTEGRAL_QUANTITY[
        differential_product.spectrum.quantity
    ]

    candidate_index = differential_index + 1
    if candidate_index >= len(products):
        return None

    candidate = products[candidate_index]

    if candidate.kind is not differential_product.kind:
        return None

    if candidate.spectrum.quantity is not integral_quantity:
        return None

    if candidate.spectrum.particle is not differential_product.spectrum.particle:
        return None

    if candidate.spectrum.source is not differential_product.spectrum.source:
        return None

    if candidate.spectrum.x != differential_product.spectrum.x:
        return None

    if candidate.spectrum.x_unit is not differential_product.spectrum.x_unit:
        return None

    return candidate


def _finite_integral_upper_bound(
    *,
    differential_product: SpectrumProduct,
    source_integral_product: SpectrumProduct | None,
) -> float:
    """Recover the declared finite domain of a paired source integral."""

    if source_integral_product is None:
        return differential_product.spectrum.x[-1]

    for step in reversed(source_integral_product.spectrum.transformation_chain):
        if step.name != GCR_FINITE_DOMAIN_INTEGRATION_STEP:
            continue

        parameters = dict(step.parameters)
        bound_unit = parameters.get("upper_energy_bound_unit")
        expected_unit = differential_product.spectrum.x_unit.value
        if bound_unit != expected_unit:
            msg = (
                "GCR paired integral finite-domain unit does not match the "
                "differential spectrum energy unit."
            )
            raise ValueError(msg)

        try:
            return float(parameters["upper_energy_bound"])
        except (KeyError, ValueError) as error:
            msg = "GCR paired integral has an invalid finite upper energy bound."
            raise ValueError(msg) from error

    return differential_product.spectrum.x[-1]


def _integral_product_from_differential_product(
    product: SpectrumProduct,
    *,
    source_integral_product: SpectrumProduct | None = None,
) -> SpectrumProduct:
    integral_quantity = _GCR_DIFFERENTIAL_TO_INTEGRAL_QUANTITY[product.spectrum.quantity]
    upper_energy_bound = _finite_integral_upper_bound(
        differential_product=product,
        source_integral_product=source_integral_product,
    )
    integral_values = integrate_differential_spectrum_finite_upper_bound(
        energies=product.spectrum.x,
        differential_values=product.spectrum.y,
        upper_energy_bound=upper_energy_bound,
        context="GCR geomagnetic penetration",
    )
    source_model = (
        source_integral_product.spectrum.model
        if source_integral_product is not None
        else product.spectrum.model
    )
    label = (
        source_integral_product.label
        if source_integral_product is not None
        else _integral_label_for_product(product)
    )
    integral_spectrum = derive_spectrum(
        product.spectrum,
        y=integral_values,
        y_unit=_integral_unit_for_quantity(integral_quantity),
        quantity=integral_quantity,
        model=f"{source_model}+derived_from_{product.spectrum.model}",
        transformation=TransformationStep(
            name="differential_to_integral_after_geomagnetic_penetration",
            version="2",
            parameters=(
                ("integration", "local_power_law_finite_domain"),
                ("upper_energy_bound", f"{upper_energy_bound:.17g}"),
                ("upper_energy_bound_unit", product.spectrum.x_unit.value),
            ),
        ),
    )

    return SpectrumProduct(
        kind=product.kind,
        spectrum=integral_spectrum,
        label=label,
    )


def _gcr_ion_symbol_from_product(product: SpectrumProduct) -> str:
    species = product.spectrum.species
    if species is not None and not species.is_aggregate:
        return species.symbol

    if product.spectrum.axis_kind is not None:
        msg = "Typed GCR HZE product requires structured individual-ion metadata."
        raise ValueError(msg)

    # Historical static fixtures only.
    parts = product.spectrum.model.split(":")

    if len(parts) < 2:
        msg = "GCR HZE product model must contain an ion symbol tag."
        raise ValueError(msg)

    symbol = parts[1]

    if symbol not in get_gost_gcr_ion_parameters():
        msg = f"GCR HZE product model contains unknown ion symbol {symbol!r}."
        raise ValueError(msg)

    return symbol


def gcr_product_mass_to_charge(product: SpectrumProduct) -> float:
    """Return the main/NEK A/Z. AKL requires its own A/q."""

    if product.spectrum.particle is Particle.PROTON:
        return 1.0

    if product.spectrum.particle is Particle.HZE:
        symbol = _gcr_ion_symbol_from_product(product)
        return get_gost_gcr_ion_parameters()[symbol].mass_to_charge

    msg = "GCR geomagnetic penetration supports only proton and HZE products."
    raise ValueError(msg)


def gcr_rigidity_grid_for_products(
    products: tuple[SpectrumProduct, ...],
) -> RigidityGrid:
    """Return a sorted rigidity grid covering GCR product energy grids."""

    values_gv: set[float] = set()

    for product in products:
        if not _is_gcr_differential_energy_product(product):
            continue

        if product.spectrum.particle is Particle.PROTON:
            values_gv.update(
                proton_kinetic_energy_to_rigidity_gv(energy_mev)
                for energy_mev in product.spectrum.x
            )
            continue

        if product.spectrum.particle is Particle.HZE:
            for ratio in (gcr_product_mass_to_charge(product), gcr_akl_mass_to_charge(product)):
                if ratio is None:
                    continue
                values_gv.update(
                    ion_kinetic_energy_per_nucleon_to_rigidity_gv(
                        kinetic_energy_mev_per_nucleon=energy,
                        mass_to_charge=ratio,
                    )
                    for energy in product.spectrum.x
                )
            continue

        msg = "GCR geomagnetic penetration requires proton or HZE products."
        raise ValueError(msg)

    if not values_gv:
        msg = "GCR geomagnetic penetration requires at least one product."
        raise ValueError(msg)

    return RigidityGrid(values_gv=tuple(sorted(values_gv)))


def _penetrate_ion(product: SpectrumProduct, penetration: PenetrationFunction) -> Spectrum1D:
    main_ratio = gcr_product_mass_to_charge(product)
    akl_ratio = gcr_akl_mass_to_charge(product)
    spectrum = product.spectrum
    if akl_ratio is None:
        return apply_hze_penetration(spectrum, penetration, main_ratio)

    values = gcr_values_with_access(
        product,
        hze_penetration_factors(spectrum, penetration, main_ratio),
        hze_penetration_factors(spectrum, penetration, akl_ratio),
    )
    return spectrum_with_access(
        spectrum=spectrum,
        penetration=penetration,
        values=values,
        charge_parameters=(
            ("main_nek_mass_to_charge", f"{main_ratio:.17g}"),
            ("akl_mass_to_charge", f"{akl_ratio:.17g}"),
            ("akl_ionic_charge_e", "1"),
            ("akl_charge_policy", AKL_CHARGE_POLICY),
            ("aggregation_order", "access_per_component_then_sum_per_bin_then_statistic"),
        ),
    )


def _monthly_spectrum(
    product: TimeResolvedGcrProduct, penetration: PenetrationFunction, monthly: NDArray[np.float64],
    grid: NDArray[np.float64],
) -> Spectrum1D:
    """Gather exact rigidity columns from the common grid, without interpolation."""

    def access(ratio: float) -> NDArray[np.float64]:
        if product.spectrum.particle is Particle.PROTON:
            nodes = np.asarray([proton_kinetic_energy_to_rigidity_gv(e) for e in product.grid])
        else:
            nodes = np.asarray([ion_kinetic_energy_per_nucleon_to_rigidity_gv(
                kinetic_energy_mev_per_nucleon=e, mass_to_charge=ratio,
            ) for e in product.grid])
        indices = np.searchsorted(grid, nodes)
        if np.any(indices >= len(grid)) or not np.array_equal(grid[indices], nodes):
            raise ValueError("Missing monthly rigidity nodes.")
        return monthly[:, indices]

    main = gcr_product_mass_to_charge(product)
    akl = gcr_akl_mass_to_charge(product)
    parameters: tuple[tuple[str, str], ...] = (("mass_to_charge", f"{main:.17g}"),)
    if akl is not None:
        parameters = (
            ("main_nek_mass_to_charge", f"{main:.17g}"),
            ("akl_mass_to_charge", f"{akl:.17g}"),
            ("akl_ionic_charge_e", "1"), ("akl_charge_policy", AKL_CHARGE_POLICY),
        )
    return spectrum_with_access(
        spectrum=product.spectrum, penetration=penetration,
        values=monthly_values(product, access(main), access(akl) if akl is not None else None),
        charge_parameters=(*parameters,
            ("aggregation_order", "access_per_component_then_sum_per_bin_then_statistic")),
    )


def _requires_months(products: tuple[SpectrumProduct, ...], config: CalculationConfig) -> bool:
    """An aggregate stripped of its time history must not silently use fixed access."""
    kinds = set()
    for product in products:
        if not _is_gcr_differential_energy_product(product):
            continue
        count = next((int(dict(step.parameters)["time_bin_count"])
                      for step in product.spectrum.transformation_chain
                      if step.name == "mission_products"), 1)
        if count > 1:
            if not isinstance(product, TimeResolvedGcrProduct):
                raise ValueError("Missing monthly GCR source history.")
            if (count != len(product.bins) or count != config.mission.lifetime_years * 12
                    or product.bin_seconds * count != seconds_for_mission_years(config.mission.lifetime_years)):
                raise ValueError("GCR history does not match the mission interval.")
        kinds.add(count > 1)
    if len(kinds) > 1:
        raise ValueError("Cannot mix static and monthly GCR sources.")
    return True in kinds


def apply_gcr_penetration_to_products(
    *,
    products: tuple[SpectrumProduct, ...],
    penetration: PenetrationFunction,
) -> tuple[SpectrumProduct, ...]:
    """Apply one fixed access to static sources or an explicit diagnostic."""
    if "source_access_policy" in dict(penetration.parameters):
        raise ValueError("The monthly operator cannot be replaced by its diagnostic mean.")
    return _apply(products, penetration, None)


def _apply(
    products: tuple[SpectrumProduct, ...], penetration: PenetrationFunction,
    monthly: NDArray[np.float64] | None,
) -> tuple[SpectrumProduct, ...]:

    transformed_products: list[SpectrumProduct] = []
    grid = np.asarray(penetration.rigidity_grid.values_gv)

    for index, product in enumerate(products):
        if not _is_gcr_differential_energy_product(product):
            continue

        source_integral_product = _matching_integral_source_product(
            products=products,
            differential_index=index,
            differential_product=product,
        )

        if monthly is not None:
            if not isinstance(product, TimeResolvedGcrProduct):
                raise ValueError("Missing GCR time history.")
            spectrum = _monthly_spectrum(product, penetration, monthly, grid)
        elif product.spectrum.particle is Particle.PROTON:
            spectrum = apply_proton_penetration(product.spectrum, penetration)
        elif product.spectrum.particle is Particle.HZE:
            spectrum = _penetrate_ion(product, penetration)
        else:
            raise ValueError("GCR geomagnetic penetration supports only proton and HZE products.")

        penetrated_product = SpectrumProduct(product.kind, spectrum, product.label)
        transformed_products.append(penetrated_product)
        transformed_products.append(_integral_product_from_differential_product(
            penetrated_product, source_integral_product=source_integral_product,
        ))

    if not transformed_products:
        msg = "GCR geomagnetic penetration requires at least one differential energy product."
        raise ValueError(msg)

    return tuple(transformed_products)


def apply_ost_geomagnetic_penetration_to_gcr_products(
    *,
    config: CalculationConfig,
    products: tuple[SpectrumProduct, ...],
    _joint_access: JointPenetration | None = None,
) -> GcrGeomagneticPenetrationOutput:
    """Build OST penetration from config and apply it to GCR products."""

    rigidity_grid = (_joint_access.gcr_mean.rigidity_grid if _joint_access is not None
                     else gcr_rigidity_grid_for_products(products))
    if _requires_months(products, config):
        if _joint_access is None:
            penetration, monthly = build_monthly_ost_penetration(config, rigidity_grid)
        else:
            penetration, monthly = _joint_access.gcr_mean, _joint_access.gcr_months
            if _joint_access.config is not config or monthly.shape != (
                config.mission.lifetime_years * 12, len(rigidity_grid.values_gv),
            ):
                raise ValueError("Shared GCR access does not match the mission.")
        output = _apply(products, penetration, monthly)
    else:
        if _joint_access is not None:
            raise ValueError("Shared GCR access requires monthly source history.")
        penetration = build_ost_penetration_function_for_config(config, rigidity_grid=rigidity_grid)
        output = apply_gcr_penetration_to_products(products=products, penetration=penetration)
    return GcrGeomagneticPenetrationOutput(
        products=output,
        penetration=penetration,
        rigidity_grid=rigidity_grid,
    )


__all__ = [
    "GcrGeomagneticPenetrationOutput",
    "apply_gcr_penetration_to_products",
    "apply_ost_geomagnetic_penetration_to_gcr_products",
    "gcr_akl_mass_to_charge",
    "gcr_product_mass_to_charge",
    "gcr_rigidity_grid_for_products",
    "gcr_values_with_access",
]
