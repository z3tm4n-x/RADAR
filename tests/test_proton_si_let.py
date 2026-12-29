from pathlib import Path

from dataclasses import replace
from math import exp, log, nextafter

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumOrdinateBasis, SpectrumQuantity
from radar.core.units import Unit
from radar.data.integrity import load_normative_integrity_manifest
from radar.shielding.proton_si_let import (
    ProtonSiLetTable,
    load_proton_si_let_table,
    map_proton_spectrum_to_let,
    proton_energy_spectrum_to_let_spectrum,
)
from radar.shielding.resources import load_normative_proton_si_let_table


def _table() -> ProtonSiLetTable:
    return ProtonSiLetTable(
        energy_mev=(1.0, 10.0, 100.0, 1000.0),
        let_total_mev_cm2_mg=(10.0, 5.0, 2.0, 1.0),
        let_electronic_mev_cm2_mg=(8.0, 4.0, 1.5, 0.7),
        let_nuclear_mev_cm2_mg=(2.0, 1.0, 0.5, 0.3),
    )


def _spectrum(
    *,
    quantity: SpectrumQuantity = SpectrumQuantity.DIFFERENTIAL_FLUENCE,
    y_unit: Unit = Unit.DIFFERENTIAL_FLUENCE,
    particle: Particle = Particle.PROTON,
) -> Spectrum1D:
    return Spectrum1D(
        x=(10.0, 100.0, 1000.0),
        y=(10.0, 20.0, 30.0),
        x_unit=Unit.MEV,
        y_unit=y_unit,
        quantity=quantity,
        particle=particle,
        source=RadiationSource.SEP,
        model="proton_total_after_al",
    )


def test_proton_si_let_table_interpolates() -> None:
    table = _table()

    assert table.total_let_at_energy(55.0) == pytest.approx(3.5)


def test_declared_proton_let_law_matches_synthetic_linear_not_log_midpoint() -> None:
    entry = load_normative_integrity_manifest().by_path("stopping/proton_si_let.csv")
    table = ProtonSiLetTable(
        energy_mev=(1.0, 100.0),
        let_total_mev_cm2_mg=(100.0, 1.0),
        let_electronic_mev_cm2_mg=(100.0, 1.0),
        let_nuclear_mev_cm2_mg=(0.0, 0.0),
    )

    assert entry.interpolation_law == "linear_linear_piecewise"
    assert table.total_let_at_energy(50.5) == 50.5
    # These endpoints give L(E)=100/E under the old claimed log-log law.
    assert table.total_let_at_energy(50.5) != pytest.approx(100.0 / 50.5)


def test_declared_proton_let_law_matches_loaded_table_segment() -> None:
    entry = load_normative_integrity_manifest().by_path("stopping/proton_si_let.csv")
    table = load_normative_proton_si_let_table()
    e0, e1 = table.energy_mev[:2]
    l0, l1 = table.let_total_mev_cm2_mg[:2]
    midpoint = (e0 + e1) / 2.0
    expected_linear = (l0 + l1) / 2.0
    log_fraction = log(midpoint / e0) / log(e1 / e0)
    alternative_log_log = exp(log(l0) + log_fraction * log(l1 / l0))

    assert entry.interpolation_law == "linear_linear_piecewise"
    assert table.total_let_at_energy(midpoint) == pytest.approx(
        expected_linear, rel=1e-14, abs=1e-15,
    )
    assert table.total_let_at_energy(midpoint) != pytest.approx(
        alternative_log_log, rel=1e-6,
    )


def test_ionization_histogram_uses_electronic_not_total_stopping() -> None:
    # The shared grid includes E=1 even though this source starts at E=10.
    # Electronic: 8, 4, 1.5, 0.7; electronic + nuclear: 10, 5, 2, 1.
    table = _table()
    assert table.electronic_let_at_energy(55.0) == 2.75
    result = proton_energy_spectrum_to_let_spectrum(spectrum=_spectrum(), table=table)
    assert result.bin_edges is not None
    assert result.bin_edges[0] == min(table.let_electronic_mev_cm2_mg)
    assert result.bin_edges[-1] == max(table.let_electronic_mev_cm2_mg)
    assert result.integral_conserved() == pytest.approx(_spectrum().integral_conserved())
    assert all(y == 0. for lo, y in zip(result.bin_edges, result.y) if lo >= 4.)
    assert ("stopping", "electronic_only") in result.transformation_chain[-1].parameters


def test_default_proton_let_bins_stop_at_electronic_extrema_and_preserve_counts():
    # Linear L(E)=E, j=2 throughout [1,10]. The first and last displayed
    # densities must also equal 2 despite their shorter widths.
    table = ProtonSiLetTable((1., 10.), (1., 10.), (1., 10.), (0., 0.))
    source = replace(_spectrum(), x=(1., 10.), y=(2., 2.))
    result, ledger = map_proton_spectrum_to_let(spectrum=source, table=table)
    edges = result.bin_edges
    assert edges is not None
    assert (edges[0], edges[-1]) == (1., 10.)
    assert edges[1:-1] == pytest.approx(tuple(10 ** ((i + 0.5) / 20) for i in range(20)))
    assert all(a < c < b for a, c, b in zip(edges, result.x, edges[1:]))
    assert result.y == pytest.approx((2.,) * 21)
    assert ledger.below_let_integral == ledger.above_let_integral == 0.
    assert result.integral_conserved() == pytest.approx(18.)


@pytest.mark.parametrize("steps", [0, 1, 2, 3, 4])
def test_narrow_synthetic_proton_let_support_preserves_measure(steps):
    high = 1.
    for _ in range(steps):
        high = nextafter(high, 2.)
    table = ProtonSiLetTable((1., 10.), (1., high), (1., high), (0., 0.))
    source = replace(_spectrum(), x=(1., 10.), y=(2., 2.))
    result, ledger = map_proton_spectrum_to_let(spectrum=source, table=table)
    assert result.bin_edges is not None
    if steps >= 2:
        assert (result.bin_edges[0], result.bin_edges[-1]) == (1., high)
    assert result.integral_conserved() == pytest.approx(18.)
    assert ledger.below_let_integral == ledger.above_let_integral == 0.


def test_explicit_let_window_separates_energy_and_let_losses() -> None:
    # A single broad energy bin, j=2 on [0,20], Si L(E)=E on [0.5,18].
    # LET centres (2,8) generate edges (1,4,16).
    source = replace(
        _spectrum(), x=(19.,), y=(2.,), bin_edges=(0., 20.),
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
    )
    table = ProtonSiLetTable((0.5, 18.), (0.5, 18.), (0.5, 18.), (0., 0.))
    result, ledger = map_proton_spectrum_to_let(
        spectrum=source, table=table, let_centers=(2., 8.),
    )
    assert result.x == (2., 8.)
    assert result.y == pytest.approx((2., 2.))
    assert ledger.counts == pytest.approx((6., 24.))
    assert ledger.outside_table_integral == pytest.approx(5.)
    assert ledger.below_let_integral == pytest.approx(1.)
    assert ledger.above_let_integral == pytest.approx(4.)
    assert any("LET window" in reason for reason in result.incomplete_reasons)
    assert result.integral_conserved() == pytest.approx(30.)


def test_one_si_table_grid_across_sources_modes_and_energy_windows() -> None:
    table = load_normative_proton_si_let_table()
    grids = set()
    for source in (RadiationSource.SEP, RadiationSource.GCR, RadiationSource.ERB):
        peak = (SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX if source is RadiationSource.SEP
                else SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX)
        for quantity in (peak, SpectrumQuantity.DIFFERENTIAL_FLUENCE):
            unit = Unit.DIFFERENTIAL_FLUX if quantity is peak else Unit.DIFFERENTIAL_FLUENCE
            for left, right in ((0.01, 100000.), (10., 50.), (2000., 3000.)):
                source_spectrum = replace(
                    _spectrum(quantity=quantity, y_unit=unit), source=source,
                    x=(left + 0.1*(right-left),), y=(3.,), bin_edges=(left, right),
                    ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
                )
                result, ledger = map_proton_spectrum_to_let(spectrum=source_spectrum, table=table)
                grids.add((result.x, result.bin_edges))
                assert ledger.outside_table_integral == 0.
                assert ledger.below_let_integral == ledger.above_let_integral == 0.
                assert result.integral_conserved() == pytest.approx(3.*(right-left), rel=5e-14)
                shifted = replace(source_spectrum, x=(left + 0.9*(right-left),))
                assert result.y == proton_energy_spectrum_to_let_spectrum(
                    spectrum=shifted, table=table,
                ).y
    assert len(grids) == 1


def test_splitting_energy_bins_at_constant_density_preserves_all_catima_let_counts() -> None:
    # Split the two bins across many Si segments, including the minimum in
    # the second bin and an unresolved edge below the first tabulated node.
    table = load_normative_proton_si_let_table()

    def convert(edges: tuple[float, ...], density: tuple[float, ...]) -> Spectrum1D:
        energy = replace(
            _spectrum(), x=tuple((a+b)/2 for a, b in zip(edges, edges[1:])), y=density,
            ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE, bin_edges=edges,
        )
        return proton_energy_spectrum_to_let_spectrum(spectrum=energy, table=table)

    coarse = convert((0.005, 2., 100000.), (3., 1e-4))
    fine = convert(
        (0.005, 0.1, 0.33, 2., 2.01, 123., 2399., 3200., 99999., 100000.),
        (3., 3., 3., 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4),
    )
    assert fine.bin_edges == coarse.bin_edges
    assert fine.y == pytest.approx(coarse.y, rel=5e-14, abs=0)
    assert fine.integral_conserved() == pytest.approx(3.*(2. - 0.01) + 1e-4*(100000.-2.))


def test_proton_energy_spectrum_to_let_fluence_spectrum() -> None:
    let_spectrum = proton_energy_spectrum_to_let_spectrum(
        spectrum=_spectrum(),
        table=_table(),
        let_centers=(1.0, 2.0, 5.0),
    )

    assert let_spectrum.x_unit is Unit.LET
    assert let_spectrum.y_unit is Unit.DIFFERENTIAL_LET_FLUENCE
    assert let_spectrum.quantity is SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE
    assert let_spectrum.particle is Particle.PROTON
    assert let_spectrum.source is RadiationSource.SEP
    assert any(value > 0.0 for value in let_spectrum.y)


def test_proton_energy_spectrum_to_let_flux_spectrum() -> None:
    let_spectrum = proton_energy_spectrum_to_let_spectrum(
        spectrum=_spectrum(
            quantity=SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
            y_unit=Unit.DIFFERENTIAL_FLUX,
        ),
        table=_table(),
        let_centers=(1.0, 2.0, 5.0),
    )

    assert let_spectrum.y_unit is Unit.DIFFERENTIAL_LET_FLUX
    assert let_spectrum.quantity is SpectrumQuantity.LET_DIFFERENTIAL_FLUX


def test_proton_let_conversion_rejects_non_protons() -> None:
    with pytest.raises(ValueError, match="proton spectrum"):
        proton_energy_spectrum_to_let_spectrum(
            spectrum=_spectrum(particle=Particle.HZE),
            table=_table(),
            let_centers=(1.0, 2.0, 5.0),
        )


def test_load_proton_si_let_table(tmp_path: Path) -> None:
    csv_path = tmp_path / "proton_si_let.csv"
    csv_path.write_text(
        "energy_mev,let_electronic_mev_cm2_mg,let_nuclear_mev_cm2_mg,let_total_mev_cm2_mg,source_sheet\n"
        "1.0,8.0,2.0,10.0,p_Si\n"
        "10.0,4.0,1.0,5.0,p_Si\n"
        "100.0,1.5,0.5,2.0,p_Si\n",
        encoding="utf-8",
    )

    table = load_proton_si_let_table(csv_path)

    assert table.total_let_at_energy(55.0) == pytest.approx(3.5)
