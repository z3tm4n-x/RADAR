import pytest

from radar.core.spectra import Spectrum1D
from radar.core.spectrum_ops import integrate_linear_point_samples
from radar.core.types import Particle, RadiationSource, SpectrumAxisKind, SpectrumQuantity
from radar.core.units import Unit
from radar.gcr.penetration import apply_gcr_penetration_to_products
from radar.gcr.products import GcrFluxTimeBin, calculate_gcr_mission_products
from radar.geomagnetic.penetration import PenetrationFunction
from radar.geomagnetic.rigidity import RigidityGrid


def _source(x: tuple[float, ...], y: tuple[float, ...], particle: Particle) -> Spectrum1D:
    return Spectrum1D(
        x=x,
        y=y,
        axis_kind=(
            SpectrumAxisKind.KINETIC_ENERGY
            if particle is Particle.PROTON
            else SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON
        ),
        x_unit=Unit.MEV if particle is Particle.PROTON else Unit.MEV_PER_NUCLEON,
        y_unit=(
            Unit.DIFFERENTIAL_FLUX
            if particle is Particle.PROTON
            else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
        ),
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUX,
        particle=particle,
        source=RadiationSource.GCR,
        model="gcr_test",
    )


def test_proton_integral_uses_transport_measure_at_every_threshold() -> None:
    grid = (1.0, 100.0, 500.0, 20_000.0, 100_000.0)
    external = calculate_gcr_mission_products(
        (
            GcrFluxTimeBin(_source(grid, (0.0, 4.0, 1.0, 0.02, 0.001), Particle.PROTON), 2.0),
            GcrFluxTimeBin(_source(grid, (0.1, 2.0, 3.0, 0.04, 0.002), Particle.PROTON), 3.0),
        )
    ).products
    orbital = apply_gcr_penetration_to_products(
        products=external,
        penetration=PenetrationFunction(
            rigidity_grid=RigidityGrid(values_gv=(0.001, 1.0, 1000.0)),
            values=(0.0, 0.5, 1.0),
            model="nonuniform_access",
        ),
    )
    assert orbital[0].spectrum.y != external[0].spectrum.y
    for products in (external, orbital):
        assert len(products) == 6
        for density, integral in zip(products[::2], products[1::2], strict=True):
            spectrum = density.spectrum
            result = integral.spectrum
            assert result.y[-1] == 0.0
            assert result.y[0] == pytest.approx(spectrum.integral_conserved(), rel=1e-14)
            for energy, value in zip(grid, result.y, strict=True):
                expected = integrate_linear_point_samples(
                    spectrum=spectrum,
                    lo_mev=energy,
                    hi_mev=100_000.0,
                )
                assert value == pytest.approx(expected, rel=1e-14)
            assert dict(result.transformation_chain[-1].parameters) == {
                "integration": "piecewise_linear_finite_domain",
                "upper_energy_bound": "100000",
                "upper_energy_bound_unit": Unit.MEV.value,
            }


@pytest.mark.parametrize(
    ("particle", "last"), [(Particle.PROTON, 80_000.0), (Particle.HZE, 100_000.0)]
)
def test_continued_protons_and_ions_retain_power_law(particle: Particle, last: float) -> None:
    # The integral of E^-2 to a finite bound is 1/E - 1/E_max.
    grid = (10_000.0, last)
    source = _source(grid, tuple(e**-2 for e in grid), particle)
    products = calculate_gcr_mission_products(
        (GcrFluxTimeBin(source, 1.0),),
        upper_energy_bound=100_000.0,
    )
    result = products.mission_integral_fluence.spectrum
    assert result.y == pytest.approx(tuple(1.0 / e - 1e-5 for e in grid))
    assert dict(result.transformation_chain[-1].parameters)["integration"] == (
        "local_power_law_finite_domain"
    )
