from __future__ import annotations

from collections.abc import Mapping
from math import sqrt

import numpy as np
import pytest
from scipy.integrate import trapezoid  # type: ignore[import-untyped]

from radar.core.constants import (
    DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    GCR_PRODUCTION_FIRST_CENTER_MEV_PER_NUCLEON,
    GCR_PRODUCTION_LAST_CENTER_MEV_PER_NUCLEON,
    GCR_REFERENCE_UPPER_BOUND_MEV_PER_NUCLEON,
)
from radar.core.products import SpectrumProduct
from radar.core.project import MissionConfig
from radar.core.spectra import Spectrum1D
from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound
from radar.core.types import (
    Particle,
    RadiationProductKind,
    SpectrumCompleteness,
    SpectrumQuantity,
)
from radar.gcr.products import GCR_FINITE_DOMAIN_INTEGRATION_STEP
from radar.gcr.model import (
    GCR_SOURCE_DOMAIN_REASON_PREFIX,
    OST_GCR_NORMATIVE_ION_ROSTER_REASON_PREFIX,
    GcrModelInput,
    OstGcrModel,
)
from radar.gcr.pipeline_shielding import (
    GcrShieldingLetPipelineProducts,
    calculate_gcr_shielding_let_products_for_thickness,
)
from radar.gcr.shielding import (
    calculate_gcr_hze_shielding_spectrum,
    calculate_gcr_proton_shielding_spectrum,
)
from radar.shielding.hze_al import (
    HZE_AL_TRANSPORT_DOMAIN_REASON_PREFIX,
    log_bin_edges_from_centers,
)
from radar.shielding.resources import (
    ShieldingNormativeTables,
    load_normative_shielding_tables,
)

_REPRESENTATIVE_SYMBOLS = ("H", "He", "Si", "Fe")
_GRID_DENSITY_SYMBOLS = ("H", "He", "Fe")
_THICKNESSES_G_CM2 = (0.01, 0.1, 1.0, 3.0, 10.0)
_ASSESSMENT_KINDS = (
    RadiationProductKind.MISSION_FLUENCE,
    RadiationProductKind.MAXIMUM_FLUX,
)
_LEGACY_300_MEV_GRID = tuple(
    energy
    for energy in DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    if energy <= 300.0
)
_EXTENDED_REFERENCE_GRID = (
    *DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
    GCR_REFERENCE_UPPER_BOUND_MEV_PER_NUCLEON,
)
_LOWER_REFERENCE_GRID = (
    10.0**-0.1,
    *DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
)


def _geometric_midpoint_refinement(grid: tuple[float, ...]) -> tuple[float, ...]:
    values: list[float] = []
    for lower, upper in zip(grid, grid[1:]):
        values.extend((lower, sqrt(lower * upper)))
    values.append(grid[-1])
    return tuple(values)


def _mission_products_by_symbol(
    energy_grid: tuple[float, ...],
) -> dict[str, SpectrumProduct]:
    model = OstGcrModel(
        energy_grid_mev_per_nucleon=energy_grid,
        symbols=_REPRESENTATIVE_SYMBOLS,
    )
    result = model.calculate(
        GcrModelInput(
            mission=MissionConfig(launch_year=2026, lifetime_years=1),
        )
    )
    return {
        product.spectrum.species.symbol: product
        for product in result.products
        if product.kind is RadiationProductKind.MISSION_FLUENCE
        and product.spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
        and product.spectrum.species is not None
    }


def _assessment_products(
    energy_grid: tuple[float, ...],
) -> tuple[SpectrumProduct, ...]:
    model = OstGcrModel(
        energy_grid_mev_per_nucleon=energy_grid,
        symbols=_GRID_DENSITY_SYMBOLS,
    )
    result = model.calculate(
        GcrModelInput(
            mission=MissionConfig(launch_year=2026, lifetime_years=5),
        )
    )
    return tuple(
        product
        for product in result.products
        if (
            product.kind is RadiationProductKind.MISSION_FLUENCE
            and product.spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
        )
        or (
            product.kind is RadiationProductKind.MAXIMUM_FLUX
            and product.spectrum.quantity
            is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
        )
    )


@pytest.fixture(scope="module")
def domain_products() -> tuple[
    Mapping[str, SpectrumProduct],
    Mapping[str, SpectrumProduct],
    Mapping[str, SpectrumProduct],
    Mapping[str, SpectrumProduct],
]:
    return (
        _mission_products_by_symbol(_LEGACY_300_MEV_GRID),
        _mission_products_by_symbol(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON),
        _mission_products_by_symbol(_EXTENDED_REFERENCE_GRID),
        _mission_products_by_symbol(_LOWER_REFERENCE_GRID),
    )


@pytest.fixture(scope="module")
def shielding_tables() -> ShieldingNormativeTables:
    return load_normative_shielding_tables()


def _integral(product: SpectrumProduct, *, first_node: int = 0) -> float:
    spectrum = product.spectrum
    return integrate_differential_spectrum_finite_upper_bound(
        energies=spectrum.x,
        differential_values=spectrum.y,
        upper_energy_bound=GCR_REFERENCE_UPPER_BOUND_MEV_PER_NUCLEON,
        context="GCR upper-domain convergence",
    )[first_node]


def _shielded_spectrum(
    product: SpectrumProduct,
    *,
    tables: ShieldingNormativeTables,
    thickness_g_cm2: float,
    proton_output_grid: tuple[float, ...] | None = None,
) -> Spectrum1D:
    spectrum = product.spectrum
    if spectrum.particle is Particle.PROTON:
        return calculate_gcr_proton_shielding_spectrum(
            spectrum=spectrum,
            tables=tables,
            thickness_g_cm2=thickness_g_cm2,
            proton_output_energy_centers_mev=proton_output_grid,
        ).total

    species = spectrum.species
    assert species is not None
    assert species.atomic_number is not None
    return calculate_gcr_hze_shielding_spectrum(
        z=species.atomic_number,
        spectrum=spectrum,
        tables=tables,
        thickness_g_cm2=thickness_g_cm2,
    ).spectrum


def _energy_spectrum(
    result: GcrShieldingLetPipelineProducts,
    *,
    kind: RadiationProductKind,
    symbol: str,
) -> Spectrum1D:
    return next(
        product.spectrum
        for product in result.shielded_products
        if product.kind is kind
        and product.spectrum.species is not None
        and product.spectrum.species.symbol == symbol
    )


def _canonical_hze_let_spectrum(
    result: GcrShieldingLetPipelineProducts,
    *,
    energy_kind: RadiationProductKind,
) -> Spectrum1D:
    let_kind = {
        RadiationProductKind.MISSION_FLUENCE: (
            RadiationProductKind.MISSION_LET_FLUENCE
        ),
        RadiationProductKind.MAXIMUM_FLUX: RadiationProductKind.MAXIMUM_LET_FLUX,
    }[energy_kind]
    return next(product.spectrum for product in result.let_products if product.kind is let_kind)


def _bin_average_at_energy(spectrum: Spectrum1D, energy: float) -> float:
    assert spectrum.bin_edges is not None
    return next(
        value
        for value, lower, upper in zip(
            spectrum.y,
            spectrum.bin_edges,
            spectrum.bin_edges[1:],
        )
        if lower <= energy < upper
    )


def _low_exit_band(
    source: Spectrum1D,
    output: Spectrum1D,
    tables: ShieldingNormativeTables,
    thickness: float,
    cut: float,
) -> float:
    """Count the partial exit interval by inverse CSDA, not a fraction of a bin."""
    assert source.species is not None and source.species.atomic_number is not None
    table = tables.hze_al_ranges_by_z[source.species.atomic_number]
    assert output.bin_edges is not None
    lo = table.energy_at_range(table.range_at_energy(output.bin_edges[0]) + thickness)
    hi = table.energy_at_range(table.range_at_energy(cut) + thickness)
    # Both preimages lie in the original source domain, even in the
    # lower-extended run. Never extrapolate the source or the range table.
    assert max(source.x[0], GCR_PRODUCTION_FIRST_CENTER_MEV_PER_NUCLEON) <= lo < hi <= source.x[-1]
    knots = (lo, *(x for x in source.x if lo < x < hi), hi)
    return float(trapezoid(np.interp(knots, source.x, source.y), x=knots))


def _protected_integrals(
    grid: tuple[float, ...],
    tables: ShieldingNormativeTables,
    *,
    include_protons: bool,
) -> dict[str, float]:
    """Full proton transport on a fixed output grid; HZE counts for E_exit >= 1."""
    products = _assessment_products(grid)
    sources = {
        (p.kind, p.spectrum.species.symbol): p.spectrum
        for p in products if p.spectrum.species is not None
    }
    integrals: dict[str, float] = {}
    for thickness in _THICKNESSES_G_CM2:
        # The legacy pipeline needs a proton product to construct its HZE-only
        # aggregate. On the extra HZE refinement do not score or recompute
        # secondary protons; they are not a constituent of that aggregate.
        result = calculate_gcr_shielding_let_products_for_thickness(
            products=products,
            tables=tables,
            thickness_g_cm2=thickness,
            include_nonelastic_survival=include_protons,
            include_secondary_protons=include_protons,
            include_mixed_let_diagnostic=False,
            proton_output_energy_centers_mev=DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
        )
        for kind in _ASSESSMENT_KINDS:
            if include_protons:
                proton = _energy_spectrum(result, kind=kind, symbol="H")
                integrals[f"{kind.value}/H/{thickness:g}"] = proton.integral_conserved()
            native_total = low_total = 0.0
            for symbol in ("He", "Fe"):
                energy = _energy_spectrum(result, kind=kind, symbol=symbol)
                source = sources[kind, symbol]
                assert source.species is not None and source.species.atomic_number is not None
                z = source.species.atomic_number
                assert energy.bin_edges is not None
                # Above the low cut, the same Al table limits the upper
                # support on all grids. Only the lowest edge needs correction.
                assert tables.hze_al_ranges_by_z[z].energy_mev_per_nucleon[-1] < grid[-1]
                native = energy.integral_conserved()
                low = _low_exit_band(source, energy, tables, thickness, grid[0])
                # A cut in exit energy is not a cut in LET. Subtract the same
                # count only after checking full conservation for each ion.
                ion_let = result.let_results_by_kind[kind].hze_let_by_z[z]
                assert ion_let.integral_conserved() == pytest.approx(native, rel=1e-12)
                native_total += native
                low_total += low
                integrals[f"{kind.value}/{symbol}/{thickness:g}"] = native - low

            aggregate = _canonical_hze_let_spectrum(result, energy_kind=kind)
            count = aggregate.integral_conserved()
            assert count == pytest.approx(native_total, rel=1e-12)
            integrals[f"{kind.value}/canonical_hze_let/{thickness:g}"] = count - low_total
    return integrals


def test_production_gcr_grid_uses_cosrad_last_center_inside_reference_domain() -> None:
    grid = DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    edges = log_bin_edges_from_centers(grid)

    assert grid[0] == GCR_PRODUCTION_FIRST_CENTER_MEV_PER_NUCLEON
    assert 300.0 in grid
    assert grid[-1] == pytest.approx(GCR_PRODUCTION_LAST_CENTER_MEV_PER_NUCLEON)
    assert edges[-1] < GCR_REFERENCE_UPPER_BOUND_MEV_PER_NUCLEON


def test_truncated_custom_grid_is_incomplete_and_is_not_continued_to_100_gev() -> None:
    model = OstGcrModel(
        energy_grid_mev_per_nucleon=_LEGACY_300_MEV_GRID,
        symbols=("H",),
    )
    source = model.calculate_source_spectra().ion("H")
    result = model.calculate(
        GcrModelInput(
            mission=MissionConfig(launch_year=2026, lifetime_years=1),
        )
    )
    mission_integral = next(
        product.spectrum
        for product in result.products
        if product.kind is RadiationProductKind.MISSION_FLUENCE
        and product.spectrum.quantity is SpectrumQuantity.INTEGRAL_FLUENCE
    )

    assert all(
        spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        for spectrum in source.all_spectra
    )
    assert mission_integral.completeness is SpectrumCompleteness.INCOMPLETE
    assert mission_integral.y[-1] == 0.0
    finite_step = next(
        step
        for step in mission_integral.transformation_chain
        if step.name == GCR_FINITE_DOMAIN_INTEGRATION_STEP
    )
    assert dict(finite_step.parameters)["upper_energy_bound"] == "300"


def test_production_grid_closes_integral_at_finite_100_gev_boundary() -> None:
    model = OstGcrModel(
        energy_grid_mev_per_nucleon=DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
        symbols=("H",),
    )
    result = model.calculate(
        GcrModelInput(
            mission=MissionConfig(launch_year=2026, lifetime_years=1),
        )
    )
    mission_integral = next(
        product.spectrum
        for product in result.products
        if product.kind is RadiationProductKind.MISSION_FLUENCE
        and product.spectrum.quantity is SpectrumQuantity.INTEGRAL_FLUENCE
    )

    # The production grid closes the finite energy domain correctly, but an OST
    # calculation containing only H is intentionally not release-complete: the
    # normative H--U ion roster is enforced independently of domain closure.
    assert mission_integral.completeness is SpectrumCompleteness.INCOMPLETE
    assert any(
        reason.startswith(OST_GCR_NORMATIVE_ION_ROSTER_REASON_PREFIX)
        for reason in mission_integral.incomplete_reasons
    )
    assert not any(
        reason.startswith(GCR_SOURCE_DOMAIN_REASON_PREFIX)
        for reason in mission_integral.incomplete_reasons
    )
    assert mission_integral.y[-1] > 0.0
    finite_step = next(
        step
        for step in mission_integral.transformation_chain
        if step.name == GCR_FINITE_DOMAIN_INTEGRATION_STEP
    )
    assert dict(finite_step.parameters)["upper_energy_bound"] == "100000"


def test_production_gcr_source_upper_bound_converges_below_one_percent(
    domain_products: tuple[
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
    ],
) -> None:
    _, production, extended, _ = domain_products

    for symbol in _REPRESENTATIVE_SYMBOLS:
        production_integral = _integral(production[symbol])
        extended_integral = _integral(extended[symbol])

        assert extended_integral > 0.0
        assert abs(extended_integral - production_integral) / extended_integral < 0.01


def test_gcr_lower_extension_adds_a_band_but_preserves_common_source(
    domain_products: tuple[
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
    ],
) -> None:
    _, production, _, lower_extended = domain_products
    refined = _mission_products_by_symbol(
        _geometric_midpoint_refinement(DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON)
    )

    for symbol in _REPRESENTATIVE_SYMBOLS:
        original, extended = production[symbol], lower_extended[symbol]
        assert extended.spectrum.x == (10.0**-0.1, *original.spectrum.x)
        assert extended.spectrum.y[1:] == original.spectrum.y
        common = _integral(extended, first_node=1)
        assert common == _integral(original)
        # This is an added 0.7943--1 MeV/n interval, not quadrature error.
        widened = _integral(extended)
        assert (widened - common) / widened > 0.01
        dense = _integral(refined[symbol])
        assert dense > 0 and abs(common - dense) / dense < 0.01, symbol


def test_gcr_proton_source_reconstruction_converges_below_one_percent() -> None:
    """Verify the source measure actually consumed by the proton CSDA map.

    The source's finite-upper-bound integral uses a log-log reconstruction,
    whereas positive-thickness proton transport integrates point samples
    piecewise linearly.  Convergence of the former cannot certify the latter.
    This inexpensive check catches inadequate source sampling before running
    the considerably slower secondary-proton quadrature.
    """

    integrals_by_grid: list[dict[RadiationProductKind, float]] = []
    for grid in (
        DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
        _geometric_midpoint_refinement(
            DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON,
        ),
    ):
        integrals_by_grid.append(
            {
                product.kind: product.spectrum.integral_conserved()
                for product in _assessment_products(grid)
                if product.spectrum.particle is Particle.PROTON
            }
        )

    production, refined = integrals_by_grid
    assert set(production) == set(refined) == set(_ASSESSMENT_KINDS)
    for kind in _ASSESSMENT_KINDS:
        assert refined[kind] > 0.0
        assert abs(production[kind] - refined[kind]) / refined[kind] < 0.01, kind


@pytest.mark.parametrize("symbol", ("Si", "Fe"))
def test_legacy_300_mev_domain_cannot_transport_last_bin_through_ten_grams(
    symbol: str,
    domain_products: tuple[
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
    ],
    shielding_tables: ShieldingNormativeTables,
) -> None:
    legacy, production, _, _ = domain_products
    legacy_spectrum = _shielded_spectrum(
        legacy[symbol],
        tables=shielding_tables,
        thickness_g_cm2=10.0,
    )
    production_spectrum = _shielded_spectrum(
        production[symbol],
        tables=shielding_tables,
        thickness_g_cm2=10.0,
    )

    assert _bin_average_at_energy(legacy_spectrum, 300.0) == 0.0
    assert _bin_average_at_energy(production_spectrum, 300.0) > 0.0
    assert any(
        "source upper support 300" in reason
        for reason in legacy_spectrum.incomplete_reasons
    )


def test_gcr_upper_bound_converges_at_every_stage4_shield_depth(
    domain_products: tuple[
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
    ],
    shielding_tables: ShieldingNormativeTables,
) -> None:
    _, production, extended, _ = domain_products

    for thickness_g_cm2 in _THICKNESSES_G_CM2:
        for symbol in _REPRESENTATIVE_SYMBOLS:
            production_spectrum = _shielded_spectrum(
                production[symbol],
                tables=shielding_tables,
                thickness_g_cm2=thickness_g_cm2,
            )
            extended_spectrum = _shielded_spectrum(
                extended[symbol],
                tables=shielding_tables,
                thickness_g_cm2=thickness_g_cm2,
            )
            production_integral = production_spectrum.integral_conserved()
            extended_integral = extended_spectrum.integral_conserved()

            assert extended_integral > 0.0
            assert (
                abs(extended_integral - production_integral) / extended_integral
                < 0.01
            )

            if symbol != "H":
                assert any(
                    reason.startswith(HZE_AL_TRANSPORT_DOMAIN_REASON_PREFIX)
                    for reason in production_spectrum.incomplete_reasons
                )


def test_gcr_lower_extension_on_common_exit_window_at_every_stage4_depth(
    domain_products: tuple[
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
        Mapping[str, SpectrumProduct],
    ],
    shielding_tables: ShieldingNormativeTables,
) -> None:
    _, production, _, lower_extended = domain_products

    # Vary only the incident lower bound. Automatic windows follow the
    # incident grid; an explicit window on just one side drops the 10 keV
    # extension on that side alone. Keep the original common-window control.
    common_grid = DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    for thickness_g_cm2 in _THICKNESSES_G_CM2:
        for symbol in _REPRESENTATIVE_SYMBOLS:
            production_spectrum = _shielded_spectrum(
                production[symbol],
                tables=shielding_tables,
                thickness_g_cm2=thickness_g_cm2,
                proton_output_grid=common_grid,
            )
            lower_extended_spectrum = _shielded_spectrum(
                lower_extended[symbol],
                tables=shielding_tables,
                thickness_g_cm2=thickness_g_cm2,
                proton_output_grid=common_grid,
            )
            production_integral = production_spectrum.integral_conserved()
            lower_extended_integral = lower_extended_spectrum.integral_conserved()
            if symbol == "H":
                assert production_spectrum.bin_edges == lower_extended_spectrum.bin_edges
            else:
                assert production_spectrum.bin_edges is not None
                band = _low_exit_band(
                    lower_extended[symbol].spectrum, lower_extended_spectrum,
                    shielding_tables, thickness_g_cm2, production_spectrum.bin_edges[0],
                )
                if symbol == "He" and thickness_g_cm2 == 0.01:
                    assert band / lower_extended_integral == pytest.approx(0.005215723, abs=1e-9)
                lower_extended_integral -= band
                assert lower_extended_integral == pytest.approx(production_integral, rel=1e-12)
            assert lower_extended_integral > 0.0
            assert (
                abs(lower_extended_integral - production_integral)
                / lower_extended_integral
                < 0.01
            )


def test_legacy_native_grid_retains_unresolved_exit_interval(
    shielding_tables: ShieldingNormativeTables,
) -> None:
    """Track the moving-edge discrepancy separately from fixed-window quadrature."""
    coarse = DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    before, after = (
        _shielded_spectrum(
            _mission_products_by_symbol(grid)["He"],
            tables=shielding_tables, thickness_g_cm2=0.01,
        )
        for grid in (coarse, _geometric_midpoint_refinement(coarse))
    )
    assert before.bin_edges is not None and after.bin_edges is not None
    assert before.bin_edges[0] < after.bin_edges[0] < 1.0
    assert before.completeness is after.completeness is SpectrumCompleteness.INCOMPLETE
    change = before.integral_conserved() / after.integral_conserved() - 1
    assert change == pytest.approx(0.00355253, abs=1e-8)


def test_gcr_protected_grid_converges_with_refinement(
    shielding_tables: ShieldingNormativeTables,
) -> None:
    """Static control on common exit windows; not the mission grid qualification."""
    coarse = DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON
    middle = _geometric_midpoint_refinement(coarse)
    fine = _geometric_midpoint_refinement(middle)
    baseline = _protected_integrals(coarse, shielding_tables, include_protons=True)
    refined = _protected_integrals(middle, shielding_tables, include_protons=True)
    hze_fine = _protected_integrals(fine, shielding_tables, include_protons=False)

    assert len(baseline) == len(_THICKNESSES_G_CM2) * len(_ASSESSMENT_KINDS) * 4
    assert baseline.keys() == refined.keys()
    assert hze_fine.keys() == {key for key in refined if "/H/" not in key}
    assert min(*baseline.values(), *refined.values(), *hze_fine.values()) > 0.0

    # The former He and LET failures at 0.01 g/cm² disappeared with V.10.
    for label, value in refined.items():
        assert abs(baseline[label] - value) / value < 0.01, label
    for kind in _ASSESSMENT_KINDS:
        key = f"{kind.value}/He/0.01"
        assert baseline[key] / refined[key] - 1 == pytest.approx(0.00282493, abs=1e-8)

    # Strict criterion for the next pair across all HZE results and both modes,
    # not a claim about a new production grid or the physical LET data.
    for label, value in hze_fine.items():
        assert abs(refined[label] - value) / value < 0.01, label
