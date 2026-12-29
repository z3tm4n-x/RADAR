"""GCR shielding and LET product construction."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite, log
from typing import Mapping, TypedDict

from radar.core.products import SpectrumProduct
from radar.core.spectra import ShieldingDescriptor, Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import (
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumLocation,
    SpectrumQuantity,
)
from radar.shielding.hze_al import HzeAlRangeTable, shield_hze_spectrum_primary_through_al
from radar.shielding.hze_si_let import (
    GCR_ZERO_AL_POINT_LET_MODEL, HzeSiLetTable, hze_energy_spectrum_to_let_spectrum,
    is_gcr_zero_al_point_input, zero_al_point_let_centers,
)
from radar.shielding.let_combined import (
    combine_hze_let_spectra,
    combine_proton_and_hze_let_spectra,
    rebin_let_spectrum_to_grid,
)
from radar.shielding.proton_al import (
    shield_proton_spectrum_primary_through_al, validate_proton_output_energy_centers,
)
from radar.shielding.proton_al_secondary import (
    calculate_secondary_proton_spectrum_through_al,
    combine_primary_and_secondary_proton_spectra,
)
from radar.shielding.proton_al_survival import (
    apply_proton_nonelastic_survival_to_primary_spectrum,
)
from radar.shielding.proton_si_let import proton_energy_spectrum_to_let_spectrum
from radar.shielding.output_grid import MIN_EXIT_MEV
from radar.shielding.proton_windows import GCR_EXIT, native_exit_window
from radar.shielding.resources import ShieldingNormativeTables

from radar.gcr.parameters import get_gost_gcr_ion_parameters

GCR_PROTON_AL_SHIELDING_MODEL = "gcr_proton_al_shielding_primary_survival_secondary"
GCR_HZE_AL_SHIELDING_MODEL = "gcr_hze_al_shielding_primary_csda"
GCR_LET_PRODUCTS_MODEL = "gcr_shielded_let_products"

GCR_AL_CENTERED_SPHERICAL_SHELL = "centered_spherical_shell"
GCR_PROTON_NONELASTIC_SURVIVAL_INCLUDED = "proton_nonelastic_survival_included"
GCR_PROTON_NONELASTIC_SURVIVAL_NOT_INCLUDED = "proton_nonelastic_survival_not_included"
GCR_SECONDARY_PROTONS_INCLUDED = "secondary_protons_included"
GCR_SECONDARY_PROTONS_NOT_INCLUDED = "secondary_protons_not_included"
GCR_HZE_NUCLEAR_ATTENUATION_NOT_INCLUDED = "heavy_ion_nuclear_attenuation_not_included"
GCR_HZE_FRAGMENTATION_NOT_INCLUDED = "heavy_ion_fragmentation_not_included"
GCR_SILICON_LET_TARGET = "silicon_let"
GCR_NO_HIDDEN_4PI = "no_hidden_4pi_factor"
GCR_LET_ENERGY_DOMAIN_REASON_PREFIX = "GCR LET energy domain incomplete"
GCR_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON = (
    "proton nonelastic survival was not included"
)
GCR_PROTON_SECONDARY_OMITTED_REASON = "secondary proton production was not included"


class _LowLevelProtonGridKwargs(TypedDict, total=False):
    output_energy_centers_mev: tuple[float, ...]
    output_bin_edges_mev: tuple[float, ...]


class _GcrProtonGridKwargs(TypedDict, total=False):
    proton_output_energy_centers_mev: tuple[float, ...]


@dataclass(frozen=True)
class GcrProtonShieldingResult:
    """Intermediate and total GCR proton spectra behind aluminium shielding."""

    primary: Spectrum1D
    primary_survived: Spectrum1D
    secondary: Spectrum1D
    total: Spectrum1D
    thickness_g_cm2: float
    nonelastic_survival: bool
    secondary_protons: bool

    def __post_init__(self) -> None:
        _validate_thickness(self.thickness_g_cm2, "GCR proton shielding thickness")

        for spectrum in (self.primary, self.primary_survived, self.secondary, self.total):
            _validate_gcr_proton_energy_spectrum(spectrum)


@dataclass(frozen=True)
class GcrHzeShieldingResult:
    """GCR HZE spectrum for one ion behind aluminium shielding."""

    z: int
    symbol: str
    spectrum: Spectrum1D
    thickness_g_cm2: float
    nuclear_attenuation: bool
    fragmentation: bool

    def __post_init__(self) -> None:
        if self.z < 2:
            msg = "GCR HZE shielding ion charge Z must be at least 2."
            raise ValueError(msg)

        if not self.symbol:
            msg = "GCR HZE shielding ion symbol must not be empty."
            raise ValueError(msg)

        _validate_thickness(self.thickness_g_cm2, "GCR HZE shielding thickness")

        if self.nuclear_attenuation:
            msg = "GCR HZE shielding result must not claim included nuclear attenuation."
            raise ValueError(msg)

        if self.fragmentation:
            msg = "GCR HZE shielding result must not claim included fragmentation."
            raise ValueError(msg)

        _validate_gcr_hze_energy_spectrum(self.spectrum)


@dataclass(frozen=True)
class GcrLetProductsResult:
    """GCR LET spectra after shielding and conversion in silicon."""

    proton_let: Spectrum1D
    hze_let_by_z: dict[int, Spectrum1D]
    hze_aggregate_let: Spectrum1D
    mixed_let_diagnostic: Spectrum1D
    let_centers: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.let_centers) < 2:
            msg = "GCR LET result must contain at least two LET centers."
            raise ValueError(msg)

        if self.proton_let.x != self.let_centers:
            msg = "GCR proton LET spectrum must use the common LET grid."
            raise ValueError(msg)

        if self.hze_aggregate_let.x != self.let_centers:
            msg = "GCR HZE aggregate LET spectrum must use the common LET grid."
            raise ValueError(msg)

        if self.mixed_let_diagnostic.x != self.let_centers:
            msg = "GCR mixed diagnostic LET spectrum must use the common LET grid."
            raise ValueError(msg)

        for spectrum in self.hze_let_by_z.values():
            if spectrum.x != self.let_centers:
                msg = "GCR HZE LET spectra must use the common LET grid."
                raise ValueError(msg)


def _validate_thickness(value: float, name: str) -> None:
    if not isfinite(value):
        msg = f"{name} must be finite."
        raise ValueError(msg)

    if value < 0.0:
        msg = f"{name} must be non-negative."
        raise ValueError(msg)


def _validate_gcr_energy_spectrum(spectrum: Spectrum1D) -> None:
    if spectrum.source is not RadiationSource.GCR:
        msg = "GCR shielding requires a GCR spectrum."
        raise ValueError(msg)

    if spectrum.quantity not in (
        SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
        SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
    ):
        msg = "GCR shielding requires mission fluence, mean flux or maximum flux."
        raise ValueError(msg)


def _validate_gcr_proton_energy_spectrum(spectrum: Spectrum1D) -> None:
    _validate_gcr_energy_spectrum(spectrum)

    if spectrum.particle is not Particle.PROTON:
        msg = "GCR proton shielding requires a proton spectrum."
        raise ValueError(msg)


def _validate_gcr_hze_energy_spectrum(spectrum: Spectrum1D) -> None:
    _validate_gcr_energy_spectrum(spectrum)

    if spectrum.particle is not Particle.HZE:
        msg = "GCR HZE shielding requires an HZE spectrum."
        raise ValueError(msg)


def _zero_spectrum_like(
    spectrum: Spectrum1D,
    *,
    model: str,
    thickness_g_cm2: float,
) -> Spectrum1D:
    return derive_spectrum(
        spectrum,
        y=tuple(0.0 for _ in spectrum.x),
        particle=Particle.PROTON,
        model=model,
        location=SpectrumLocation.BEHIND_SHIELD,
        shielding=ShieldingDescriptor(
            material="aluminium",
            areal_density_g_cm2=thickness_g_cm2,
        ),
        transformation=TransformationStep(
            name="secondary_protons_omitted",
            version="1",
            parameters=(("thickness_g_cm2", f"{thickness_g_cm2:.17g}"),),
        ),
    )


def _restrict_energy_spectrum_to_table_domain(
    spectrum: Spectrum1D,
    *,
    minimum_energy: float,
    maximum_energy: float,
    table_name: str,
) -> Spectrum1D:
    """Return the tabulated subset and make any truncation explicit."""

    selected = tuple(
        index
        for index, energy in enumerate(spectrum.x)
        if minimum_energy <= energy <= maximum_energy
    )
    if len(selected) < 2:
        msg = (
            f"{table_name} has fewer than two source-spectrum points within "
            f"{minimum_energy:g}..{maximum_energy:g} MeV/nucleon."
        )
        raise ValueError(msg)

    restricted = derive_spectrum(
        spectrum,
        x=tuple(spectrum.x[index] for index in selected),
        y=tuple(spectrum.y[index] for index in selected),
        bin_edges=(
            None
            if spectrum.bin_edges is None
            else spectrum.bin_edges[selected[0] : selected[-1] + 2]
        ),
        transformation=TransformationStep(
            name="gcr_let_table_energy_domain_restriction",
            version="1",
            parameters=(
                ("table", table_name),
                ("minimum_energy", f"{minimum_energy:.17g}"),
                ("maximum_energy", f"{maximum_energy:.17g}"),
            ),
        ),
    )
    if selected == tuple(range(len(spectrum.x))):
        return restricted

    return mark_spectrum_incomplete(
        restricted,
        f"{GCR_LET_ENERGY_DOMAIN_REASON_PREFIX}: {table_name} support "
        f"{minimum_energy:.17g}..{maximum_energy:.17g} MeV/nucleon does not "
        f"cover source grid {spectrum.x[0]:.17g}..{spectrum.x[-1]:.17g} "
        "MeV/nucleon",
    )


def _gcr_ion_symbol_from_product(product: SpectrumProduct) -> str:
    species = product.spectrum.species
    if species is None and product.spectrum.axis_kind is None:
        # Compatibility for historical static test fixtures only. Typed
        # calculation products are forbidden from recovering Z from labels.
        parts = product.spectrum.model.split(":")
        if len(parts) < 2:
            msg = "Legacy GCR HZE product model must contain an ion symbol tag."
            raise ValueError(msg)
        symbol = parts[1].split("+", maxsplit=1)[0]
        parameters = get_gost_gcr_ion_parameters().get(symbol)
        if parameters is None or parameters.z < 2:
            msg = "Legacy GCR HZE product model must identify a known heavy ion."
            raise ValueError(msg)
        return symbol
    if species is None or species.is_aggregate:
        msg = "GCR HZE product requires structured individual-ion metadata."
        raise ValueError(msg)
    if species.atomic_number is None or species.atomic_number < 2:
        msg = "GCR HZE product structured metadata must identify Z>=2."
        raise ValueError(msg)
    return species.symbol


def gcr_hze_charge_number_from_product(product: SpectrumProduct) -> int:
    """Return charge number Z from structured GCR species metadata."""

    _ = _gcr_ion_symbol_from_product(product)
    species = product.spectrum.species
    if species is not None:
        assert species.atomic_number is not None
        return species.atomic_number
    symbol = _gcr_ion_symbol_from_product(product)
    return get_gost_gcr_ion_parameters()[symbol].z


def _proton_total_model(
    *,
    input_model: str,
    include_nonelastic_survival: bool,
    include_secondary_protons: bool,
) -> str:
    survival = (
        GCR_PROTON_NONELASTIC_SURVIVAL_INCLUDED
        if include_nonelastic_survival
        else GCR_PROTON_NONELASTIC_SURVIVAL_NOT_INCLUDED
    )
    secondary = (
        GCR_SECONDARY_PROTONS_INCLUDED
        if include_secondary_protons
        else GCR_SECONDARY_PROTONS_NOT_INCLUDED
    )

    return (
        f"{input_model}+{GCR_PROTON_AL_SHIELDING_MODEL}+"
        f"{GCR_AL_CENTERED_SPHERICAL_SHELL}+{survival}+{secondary}+"
        f"{GCR_NO_HIDDEN_4PI}"
    )


def calculate_gcr_proton_shielding_spectrum(
    *,
    spectrum: Spectrum1D,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
    include_nonelastic_survival: bool = True,
    include_secondary_protons: bool = True,
    survival_integration_steps: int = 64,
    secondary_depth_steps: int = 24,
    proton_output_energy_centers_mev: tuple[float, ...] | None = None,
) -> GcrProtonShieldingResult:
    """Calculate proton components; a separate output grid applies only above zero shield."""

    validate_proton_output_energy_centers(proton_output_energy_centers_mev)
    output_grid_kwargs: _LowLevelProtonGridKwargs = {}
    if proton_output_energy_centers_mev is not None:
        output_grid_kwargs["output_energy_centers_mev"] = proton_output_energy_centers_mev
    elif thickness_g_cm2 > 0.0 and tables.proton_al_range.energy_mev[0] <= MIN_EXIT_MEV:
        window = (GCR_EXIT if spectrum.x[-1] == GCR_EXIT.edges[-1]
                  else native_exit_window(spectrum.x, spectrum.bin_edges))
        output_grid_kwargs = {
            "output_energy_centers_mev": window.centers,
            "output_bin_edges_mev": window.edges,
        }
    _validate_thickness(thickness_g_cm2, "GCR proton shielding thickness")
    _validate_gcr_proton_energy_spectrum(spectrum)

    primary = shield_proton_spectrum_primary_through_al(
        spectrum=spectrum,
        table=tables.proton_al_range,
        thickness_g_cm2=thickness_g_cm2,
        **output_grid_kwargs,
    )

    if include_nonelastic_survival:
        primary_survived = apply_proton_nonelastic_survival_to_primary_spectrum(
            spectrum=spectrum,
            stopping_table=tables.proton_al_range,
            cross_section_table=tables.al27_nonelastic_xs,
            thickness_g_cm2=thickness_g_cm2,
            integration_steps=survival_integration_steps,
            **output_grid_kwargs,
        )
    else:
        primary_survived = primary

    if include_secondary_protons and thickness_g_cm2 > 0.0 and tables.mission_gl4 is not None:
        secondary = tables.mission_gl4.secondary(spectrum, primary_survived, thickness_g_cm2)
    elif include_secondary_protons:
        secondary = calculate_secondary_proton_spectrum_through_al(
            incident_spectrum=spectrum,
            stopping_table=tables.proton_al_range,
            kernel=tables.secondary_proton_kernel,
            thickness_g_cm2=thickness_g_cm2,
            depth_steps=secondary_depth_steps,
            **output_grid_kwargs,
        )
    else:
        secondary = _zero_spectrum_like(
            primary_survived,
            model=f"{spectrum.model}+{GCR_SECONDARY_PROTONS_NOT_INCLUDED}",
            thickness_g_cm2=thickness_g_cm2,
        )

    total = combine_primary_and_secondary_proton_spectra(
        primary=primary_survived,
        secondary=secondary,
        model=_proton_total_model(
            input_model=spectrum.model,
            include_nonelastic_survival=include_nonelastic_survival,
            include_secondary_protons=include_secondary_protons,
        ),
    )
    if thickness_g_cm2 > 0.0:
        omitted_reasons: list[str] = []
        if not include_nonelastic_survival:
            omitted_reasons.append(GCR_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON)
        if not include_secondary_protons:
            omitted_reasons.append(GCR_PROTON_SECONDARY_OMITTED_REASON)
        if omitted_reasons:
            total = mark_spectrum_incomplete(total, *omitted_reasons)

    return GcrProtonShieldingResult(
        primary=primary,
        primary_survived=primary_survived,
        secondary=secondary,
        total=total,
        thickness_g_cm2=thickness_g_cm2,
        nonelastic_survival=include_nonelastic_survival,
        secondary_protons=include_secondary_protons,
    )


def calculate_gcr_proton_shielding_product(
    *,
    product: SpectrumProduct,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
    include_nonelastic_survival: bool = True,
    include_secondary_protons: bool = True,
    survival_integration_steps: int = 64,
    secondary_depth_steps: int = 24,
    proton_output_energy_centers_mev: tuple[float, ...] | None = None,
) -> SpectrumProduct:
    """Calculate one GCR proton behind-shielding product."""

    validate_proton_output_energy_centers(proton_output_energy_centers_mev)
    output_grid_kwargs: _GcrProtonGridKwargs = {}
    if proton_output_energy_centers_mev is not None:
        output_grid_kwargs["proton_output_energy_centers_mev"] = proton_output_energy_centers_mev
    result = calculate_gcr_proton_shielding_spectrum(
        spectrum=product.spectrum,
        tables=tables,
        thickness_g_cm2=thickness_g_cm2,
        include_nonelastic_survival=include_nonelastic_survival,
        include_secondary_protons=include_secondary_protons,
        survival_integration_steps=survival_integration_steps,
        secondary_depth_steps=secondary_depth_steps,
        **output_grid_kwargs,
    )

    source_label = product.label or product.kind.value

    return SpectrumProduct(
        kind=product.kind,
        spectrum=result.total,
        label=f"{source_label} behind Al shield {thickness_g_cm2:g} g/cm^2",
    )


def _hze_table_for_z(
    *,
    tables: ShieldingNormativeTables,
    z: int,
) -> HzeAlRangeTable:
    try:
        return tables.hze_al_ranges_by_z[z]
    except KeyError as exc:
        msg = f"No GCR HZE aluminium range table is available for Z={z}."
        raise ValueError(msg) from exc


def _hze_model(*, input_model: str, z: int, symbol: str) -> str:
    return (
        f"{input_model}+Z{z}_{symbol}+{GCR_HZE_AL_SHIELDING_MODEL}+"
        f"{GCR_AL_CENTERED_SPHERICAL_SHELL}+"
        f"{GCR_HZE_NUCLEAR_ATTENUATION_NOT_INCLUDED}+"
        f"{GCR_HZE_FRAGMENTATION_NOT_INCLUDED}+{GCR_NO_HIDDEN_4PI}"
    )


def _zero_hze_identity_without_table(
    *,
    z: int,
    spectrum: Spectrum1D,
) -> tuple[Spectrum1D, str]:
    species = spectrum.species
    if (
        species is None
        or species.is_aggregate
        or species.atomic_number != z
    ):
        msg = (
            "Zero-thickness GCR HZE identity without a range table requires "
            f"structured individual-ion metadata for Z={z}."
        )
        raise ValueError(msg)

    return (
        derive_spectrum(
            spectrum,
            model=f"{spectrum.model}+zero_aluminium_identity",
            location=SpectrumLocation.BEHIND_SHIELD,
            shielding=ShieldingDescriptor(
                material="aluminium",
                areal_density_g_cm2=0.0,
            ),
            transformation=TransformationStep(
                name="zero_aluminium_identity",
                version="1",
                parameters=(("thickness_g_cm2", "0"),),
            ),
        ),
        species.symbol,
    )


def calculate_gcr_hze_shielding_spectrum(
    *,
    z: int,
    spectrum: Spectrum1D,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
) -> GcrHzeShieldingResult:
    """Calculate one GCR HZE ion spectrum behind aluminium shielding."""

    _validate_thickness(thickness_g_cm2, "GCR HZE shielding thickness")
    _validate_gcr_hze_energy_spectrum(spectrum)

    table = tables.hze_al_ranges_by_z.get(z)
    if table is None and thickness_g_cm2 == 0.0:
        shielded, symbol = _zero_hze_identity_without_table(z=z, spectrum=spectrum)
        return GcrHzeShieldingResult(
            z=z,
            symbol=symbol,
            spectrum=shielded,
            thickness_g_cm2=0.0,
            nuclear_attenuation=False,
            fragmentation=False,
        )
    if table is None:
        table = _hze_table_for_z(tables=tables, z=z)
    shielded = shield_hze_spectrum_primary_through_al(
        spectrum=spectrum,
        table=table,
        thickness_g_cm2=thickness_g_cm2,
        model=_hze_model(input_model=spectrum.model, z=table.z, symbol=table.symbol),
    )
    if thickness_g_cm2 > 0.0 and shielded.axis_kind is not None:
        shielded = mark_spectrum_incomplete(
            shielded,
            "heavy-ion nuclear attenuation is not included",
            "heavy-ion fragmentation is not included",
            "HZE aluminium range dataset release eligibility has not been established",
        )

    return GcrHzeShieldingResult(
        z=table.z,
        symbol=table.symbol,
        spectrum=shielded,
        thickness_g_cm2=thickness_g_cm2,
        nuclear_attenuation=False,
        fragmentation=False,
    )


def calculate_gcr_hze_shielding_product(
    *,
    product: SpectrumProduct,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
) -> SpectrumProduct:
    """Calculate one GCR HZE behind-shielding product."""

    z = gcr_hze_charge_number_from_product(product)
    result = calculate_gcr_hze_shielding_spectrum(
        z=z,
        spectrum=product.spectrum,
        tables=tables,
        thickness_g_cm2=thickness_g_cm2,
    )

    source_label = product.label or product.kind.value
    label = (
        f"{source_label} Z={result.z} {result.symbol} behind Al shield {thickness_g_cm2:g} g/cm^2"
    )

    return SpectrumProduct(
        kind=product.kind,
        spectrum=result.spectrum,
        label=label,
    )


def calculate_gcr_shielding_products(
    *,
    products: tuple[SpectrumProduct, ...],
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
    include_nonelastic_survival: bool = True,
    include_secondary_protons: bool = True,
    survival_integration_steps: int = 64,
    secondary_depth_steps: int = 24,
    proton_output_energy_centers_mev: tuple[float, ...] | None = None,
) -> tuple[SpectrumProduct, ...]:
    """Calculate GCR behind-shielding products for protons and HZE ions."""

    validate_proton_output_energy_centers(proton_output_energy_centers_mev)
    output_grid_kwargs: _GcrProtonGridKwargs = {}
    if proton_output_energy_centers_mev is not None:
        output_grid_kwargs["proton_output_energy_centers_mev"] = proton_output_energy_centers_mev
    if not products:
        msg = "GCR shielding requires at least one product."
        raise ValueError(msg)

    shielded: list[SpectrumProduct] = []

    for product in products:
        if product.spectrum.particle is Particle.PROTON:
            shielded.append(
                calculate_gcr_proton_shielding_product(
                    product=product,
                    tables=tables,
                    thickness_g_cm2=thickness_g_cm2,
                    include_nonelastic_survival=include_nonelastic_survival,
                    include_secondary_protons=include_secondary_protons,
                    survival_integration_steps=survival_integration_steps,
                    secondary_depth_steps=secondary_depth_steps,
                    **output_grid_kwargs,
                )
            )
            continue

        if product.spectrum.particle is Particle.HZE:
            shielded.append(
                calculate_gcr_hze_shielding_product(
                    product=product,
                    tables=tables,
                    thickness_g_cm2=thickness_g_cm2,
                )
            )
            continue

        msg = "GCR shielding supports only proton and HZE products."
        raise ValueError(msg)

    return tuple(shielded)


def _log_grid(min_value: float, max_value: float, count: int) -> tuple[float, ...]:
    if count < 2:
        msg = "LET grid must contain at least two centers."
        raise ValueError(msg)

    if min_value <= 0.0 or max_value <= 0.0:
        msg = "LET grid bounds must be positive."
        raise ValueError(msg)

    if not isfinite(min_value) or not isfinite(max_value):
        msg = "LET grid bounds must be finite."
        raise ValueError(msg)

    if max_value < min_value:
        msg = "LET grid upper bound must not be below lower bound."
        raise ValueError(msg)

    if min_value == max_value:
        return (min_value / 2.0, min_value, min_value * 2.0)

    log_min = log(min_value)
    log_max = log(max_value)

    return tuple(exp(log_min + (log_max - log_min) * index / (count - 1)) for index in range(count))


def _default_common_let_centers(grids: list[tuple[float, ...]]) -> tuple[float, ...]:
    if not grids:
        msg = "At least one LET spectrum is required to build a common LET grid."
        raise ValueError(msg)

    min_let = min(grid[0] for grid in grids)
    max_let = max(grid[-1] for grid in grids)
    count = max(map(len, grids))

    return _log_grid(min_let, max_let, count)


def _validate_energy_quantities_match(
    *,
    proton: GcrProtonShieldingResult,
    hze_by_z: Mapping[int, GcrHzeShieldingResult],
) -> None:
    quantity = proton.total.quantity

    for z, result in hze_by_z.items():
        if result.spectrum.quantity is not quantity:
            msg = (
                "GCR LET construction requires proton and HZE spectra with the same "
                f"energy quantity; Z={z} has {result.spectrum.quantity.value}, "
                f"expected {quantity.value}."
            )
            raise ValueError(msg)


def _product_kind_from_energy_quantity(quantity: SpectrumQuantity) -> RadiationProductKind:
    if quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE:
        return RadiationProductKind.MISSION_LET_FLUENCE

    if quantity is SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX:
        return RadiationProductKind.MEAN_LET_FLUX

    if quantity is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX:
        return RadiationProductKind.MAXIMUM_LET_FLUX

    msg = f"Cannot infer GCR LET product kind from energy quantity {quantity.value}."
    raise ValueError(msg)


def _hze_aggregate_let_model(input_model: str) -> str:
    return (
        f"{input_model}+{GCR_LET_PRODUCTS_MODEL}+hze_primary_after_al+"
        f"{GCR_SILICON_LET_TARGET}+{GCR_NO_HIDDEN_4PI}+hze_direct_ion_only"
    )


def _mixed_let_diagnostic_model(input_model: str) -> str:
    return (
        f"{input_model}+{GCR_LET_PRODUCTS_MODEL}+"
        f"proton_total_after_al+hze_primary_after_al+"
        f"{GCR_SILICON_LET_TARGET}+{GCR_NO_HIDDEN_4PI}+diagnostic_only"
    )


def _hze_let_table_for_z(
    *,
    tables: ShieldingNormativeTables,
    z: int,
) -> HzeSiLetTable:
    try:
        return tables.hze_si_let_by_z[z]
    except KeyError as exc:
        msg = f"No GCR HZE silicon LET table is available for Z={z}."
        raise ValueError(msg) from exc


def _with_zero_al_hze_balance(aggregate: Spectrum1D, by_z: Mapping[int, Spectrum1D]) -> Spectrum1D:
    """Keep the per-ion accounting visible in the persisted HZE aggregate.

    The aggregate inherits its first ion's chain. Its single-ion ledger must
    not be read as a total. Use the losslessly serialized final mapping ledgers;
    never infer missing ions or off-table counts from the output histogram.
    """
    ledgers = []
    for z in sorted(by_z):
        step = by_z[z].transformation_chain[-1]
        if step.name != GCR_ZERO_AL_POINT_LET_MODEL:
            raise ValueError("A zero-Al HZE balance requires directly mapped point spectra.")
        ledgers.append(dict(step.parameters))
    keys = ("source_integral", "supported_integral", "outside_si_table_integral",
            "below_let_window_integral", "above_let_window_integral", "mapped_integral")
    return derive_spectrum(aggregate, transformation=TransformationStep(
        name="gcr_zero_al_hze_let_balance", version="1", parameters=(
            ("ledger_scope", "represented_ions_only"), ("charges", ",".join(map(str, sorted(by_z)))),
            ("integral_unit", ledgers[0]["integral_unit"]),
            *((k, repr(fsum(float(row[k]) for row in ledgers))) for k in keys),
        ),
    ))


def calculate_gcr_let_products(
    *,
    proton: GcrProtonShieldingResult,
    hze_by_z: Mapping[int, GcrHzeShieldingResult],
    tables: ShieldingNormativeTables,
    let_centers: tuple[float, ...] | None = None,
) -> GcrLetProductsResult:
    """Build proton, HZE and combined GCR LET spectra in silicon."""

    if not hze_by_z:
        msg = "GCR LET construction requires at least one HZE shielding result."
        raise ValueError(msg)

    _validate_energy_quantities_match(proton=proton, hze_by_z=hze_by_z)

    proton_energy_for_let = _restrict_energy_spectrum_to_table_domain(
        proton.total,
        minimum_energy=tables.proton_si_let.energy_mev[0],
        maximum_energy=tables.proton_si_let.energy_mev[-1],
        table_name="proton silicon LET table",
    )
    proton_let_raw = proton_energy_spectrum_to_let_spectrum(
        spectrum=proton_energy_for_let,
        table=tables.proton_si_let,
    )

    hze_let_raw_by_z: dict[int, Spectrum1D] = {}
    point_inputs: dict[int, tuple[Spectrum1D, HzeSiLetTable]] = {}
    grids = [proton_let_raw.x]

    for z, hze_result in sorted(hze_by_z.items()):
        table = _hze_let_table_for_z(tables=tables, z=z)
        if is_gcr_zero_al_point_input(hze_result.spectrum):
            # Keep source points *outside* the Si support: they bracket its exact
            # endpoints. Map directly into the final LET bins, without rebinning
            # an intermediate histogram (which would alter the shape).
            point_inputs[z] = hze_result.spectrum, table
            if let_centers is None:
                grids.append(zero_al_point_let_centers(hze_result.spectrum, table))
            continue
        hze_energy_for_let = _restrict_energy_spectrum_to_table_domain(
            hze_result.spectrum,
            minimum_energy=table.energy_mev_per_nucleon[0],
            maximum_energy=table.energy_mev_per_nucleon[-1],
            table_name=f"Z={z} HZE silicon LET table",
        )
        hze_let_raw_by_z[z] = hze_energy_spectrum_to_let_spectrum(
            spectrum=hze_energy_for_let,
            table=table,
        )
        grids.append(hze_let_raw_by_z[z].x)

    output_centers = _default_common_let_centers(grids) if let_centers is None else let_centers

    proton_let = rebin_let_spectrum_to_grid(
        spectrum=proton_let_raw,
        let_centers=output_centers,
    )
    hze_let_by_z = {
        z: rebin_let_spectrum_to_grid(
            spectrum=spectrum,
            let_centers=output_centers,
        )
        for z, spectrum in hze_let_raw_by_z.items()
    }
    for z, (point_spectrum, table) in point_inputs.items():
        hze_let_by_z[z] = hze_energy_spectrum_to_let_spectrum(
            spectrum=point_spectrum, table=table, let_centers=output_centers,
        )

    hze_spectra = tuple(hze_let_by_z[z] for z in sorted(hze_let_by_z))
    first_hze_model = hze_spectra[0].model
    hze_aggregate_let = combine_hze_let_spectra(
        hze_let_spectra=hze_spectra,
        let_centers=None if point_inputs else output_centers,
        model=_hze_aggregate_let_model(first_hze_model),
    )
    if point_inputs and len(point_inputs) == len(hze_spectra):
        hze_aggregate_let = _with_zero_al_hze_balance(hze_aggregate_let, hze_let_by_z)
    mixed_let_diagnostic = combine_proton_and_hze_let_spectra(
        proton_let=proton_let,
        hze_let_spectra=hze_spectra,
        let_centers=None if point_inputs else output_centers,
        model=_mixed_let_diagnostic_model(proton.total.model),
    )

    return GcrLetProductsResult(
        proton_let=proton_let,
        hze_let_by_z=hze_let_by_z,
        hze_aggregate_let=hze_aggregate_let,
        mixed_let_diagnostic=mixed_let_diagnostic,
        let_centers=output_centers,
    )


def calculate_gcr_combined_let_product(
    *,
    proton: GcrProtonShieldingResult,
    hze_by_z: Mapping[int, GcrHzeShieldingResult],
    tables: ShieldingNormativeTables,
    let_centers: tuple[float, ...] | None = None,
    product_kind: RadiationProductKind | None = None,
    label: str = "",
) -> SpectrumProduct:
    """Return the mixed proton+HZE diagnostic LET product."""

    result = calculate_gcr_let_products(
        proton=proton,
        hze_by_z=hze_by_z,
        tables=tables,
        let_centers=let_centers,
    )
    output_kind = product_kind or _product_kind_from_energy_quantity(proton.total.quantity)

    return SpectrumProduct(
        kind=output_kind,
        spectrum=result.mixed_let_diagnostic,
        label=label
        or f"GCR mixed proton+HZE diagnostic LET behind Al shield {proton.thickness_g_cm2:g} g/cm^2",
    )


def calculate_gcr_hze_aggregate_let_product(
    *,
    proton: GcrProtonShieldingResult,
    hze_by_z: Mapping[int, GcrHzeShieldingResult],
    tables: ShieldingNormativeTables,
    let_centers: tuple[float, ...] | None = None,
    product_kind: RadiationProductKind | None = None,
    label: str = "",
) -> SpectrumProduct:
    """Return the HZE-only direct-ion assessment LET product."""

    result = calculate_gcr_let_products(
        proton=proton,
        hze_by_z=hze_by_z,
        tables=tables,
        let_centers=let_centers,
    )
    output_kind = product_kind or _product_kind_from_energy_quantity(proton.total.quantity)
    return SpectrumProduct(
        kind=output_kind,
        spectrum=result.hze_aggregate_let,
        label=label
        or f"GCR HZE direct-ion LET behind Al shield {proton.thickness_g_cm2:g} g/cm^2",
    )


__all__ = [
    "GCR_HZE_AL_SHIELDING_MODEL",
    "GCR_HZE_FRAGMENTATION_NOT_INCLUDED",
    "GCR_HZE_NUCLEAR_ATTENUATION_NOT_INCLUDED",
    "GCR_LET_PRODUCTS_MODEL",
    "GCR_NO_HIDDEN_4PI",
    "GCR_PROTON_AL_SHIELDING_MODEL",
    "GCR_PROTON_NONELASTIC_SURVIVAL_OMITTED_REASON",
    "GCR_PROTON_SECONDARY_OMITTED_REASON",
    "GcrHzeShieldingResult",
    "GcrLetProductsResult",
    "GcrProtonShieldingResult",
    "calculate_gcr_combined_let_product",
    "calculate_gcr_hze_aggregate_let_product",
    "calculate_gcr_hze_shielding_product",
    "calculate_gcr_hze_shielding_spectrum",
    "calculate_gcr_let_products",
    "calculate_gcr_proton_shielding_product",
    "calculate_gcr_proton_shielding_spectrum",
    "calculate_gcr_shielding_products",
    "gcr_hze_charge_number_from_product",
]
