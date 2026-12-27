from math import exp, inf, nan, sqrt

import pytest

from radar.core.types import (
    Particle,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.gcr.components import (
    GostGcrSolarState,
    OstGcrSolarState,
    gost_main_gcr_differential_flux_directional_m2_s_sr_gev,
    ost_akl_differential_flux_omnidirectional_cm2_s_mev_per_nucleon,
    ost_main_gcr_differential_flux_directional_cm2_s_sr_mev,
    ost_nek_differential_flux_omnidirectional_cm2_s_mev_per_nucleon,
)
from radar.gcr.kinematics import (
    low_energy_directional_cm2_mev_to_omnidirectional_cm2_mev,
    main_gcr_directional_m2_gev_to_omnidirectional_cm2_mev,
    mev_per_nucleon_to_gev_per_nucleon,
)
from radar.gcr.parameters import (
    get_gost_gcr_ion_parameters,
    get_ost_akl_parameters,
    get_ost_gcr_ion_parameters,
    get_ost_nek_parameter,
)
from radar.gcr.source_spectra import (
    GOST_GCR_HYBRID_INCOMPLETE_REASON,
    GOST_GCR_PARTIAL_LOW_ENERGY_REASON,
    GCR_SOURCE_SPECTRA_UNITS_NOTE,
    GOST_GCR_SOURCE_SPECTRA_MODEL,
    OST_AKL_CONVENTIONS_INCOMPLETE_REASON,
    OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON,
    OST_NEK_HE_BC_INCOMPLETE_REASON,
    OST_GCR_SOURCE_SPECTRA_MODEL,
    calculate_gost_gcr_source_spectra_outside_magnetosphere,
    calculate_ost_gcr_source_spectra_outside_magnetosphere,
)


def _gost_state() -> GostGcrSolarState:
    return GostGcrSolarState(wolf_number=70.0, wolf_version="1.0")


def _ost_state() -> OstGcrSolarState:
    return OstGcrSolarState(
        wolf_current=60.0,
        wolf_lagged=50.0,
        wolf_min=10.0,
        wolf_max=100.0,
        cycle_number=24,
        after_polarity_reversal=True,
    )


def test_v1_area_conversion_provenance_follows_component_not_caller_version() -> None:
    ost = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0, 100.0), solar_state=_ost_state(),
        nek_wolf_number=60.0, akl_years_from_cycle_start=2.0,
        symbols=("C",), version="custom-run",
    ).ion("C")
    gost = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0, 100.0), solar_state=_gost_state(),
        nek_wolf_number=60.0, akl_years_from_cycle_start=2.0,
        symbols=("C",), version="custom-run",
    ).ion("C")
    key = "ost_v1_main_conversion_to_omni_cm2_per_mev"
    for spectrum in (ost.main, ost.total):
        assert dict(spectrum.transformation_chain[0].parameters)[key] == "4*pi*1e-7"
    for spectrum in (ost.nek, ost.akl, gost.main, gost.nek, gost.akl, gost.total):
        assert key not in dict(spectrum.transformation_chain[0].parameters)


def test_gost_gcr_source_spectra_build_total_proton_from_main_and_nek() -> None:
    energy_grid = (10.0, 100.0)
    nek_wolf = 70.0
    result = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=energy_grid,
        solar_state=_gost_state(),
        nek_wolf_number=nek_wolf,
        akl_years_from_cycle_start=2.0,
        symbols=("H",),
    )

    ion = result.ion("H")
    parameters = get_gost_gcr_ion_parameters()["H"]
    nek_parameters = get_ost_nek_parameter(1)
    assert nek_parameters is not None

    expected_main: list[float] = []
    expected_nek: list[float] = []

    for energy_mev in energy_grid:
        main_directional = gost_main_gcr_differential_flux_directional_m2_s_sr_gev(
            kinetic_energy_gev_per_nucleon=mev_per_nucleon_to_gev_per_nucleon(
                energy_mev,
            ),
            parameters=parameters,
            solar_state=_gost_state(),
        )
        expected_main.append(
            main_gcr_directional_m2_gev_to_omnidirectional_cm2_mev(
                main_directional,
            )
        )

        expected_nek.append(
            ost_nek_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
                kinetic_energy_mev_per_nucleon=energy_mev,
                parameters=nek_parameters,
                wolf_number=nek_wolf,
            )
        )

    assert ion.main.y == pytest.approx(tuple(expected_main))
    assert ion.nek.y == pytest.approx(tuple(expected_nek))
    assert ion.akl.y == pytest.approx((0.0, 0.0))
    assert ion.total.y == pytest.approx(
        tuple(main + nek for main, nek in zip(expected_main, expected_nek, strict=True))
    )


@pytest.mark.parametrize("grid", [(5.0, 20.0), (5.0, 10.0, 20.0)])
def test_gost_low_energy_is_partial_without_interpolation_of_main(grid: tuple[float, ...]) -> None:
    from math import nextafter

    from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound

    result = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=grid, solar_state=_gost_state(),
        nek_wolf_number=70.0, akl_years_from_cycle_start=2.0, symbols=("H", "He", "C"),
    )
    for ion in result.ions:
        assert ion.main.x == (10.0, 20.0)
        assert ion.nek.x == ion.akl.x == ion.total.x == (5.0, nextafter(10.0, 0.0), 10.0, 20.0)
        assert ion.total.completeness is SpectrumCompleteness.INCOMPLETE
        assert GOST_GCR_PARTIAL_LOW_ENERGY_REASON in ion.total.incomplete_reasons
        for component in (ion.main, ion.nek, ion.akl):
            assert GOST_GCR_PARTIAL_LOW_ENERGY_REASON not in component.incomplete_reasons
        below = tuple(n + a for n, a in zip(ion.nek.y[:2], ion.akl.y[:2], strict=True))
        assert ion.total.y[:2] == below
        assert below[0] > 0
        assert ion.total.y[2] == ion.main.y[0] + ion.nek.y[2] + ion.akl.y[2]
        # A single node at 10 would leak the main term across the preceding interval.
        integral = integrate_differential_spectrum_finite_upper_bound(
            energies=ion.total.x, differential_values=ion.total.y, upper_energy_bound=20.0,
        )
        partial = integrate_differential_spectrum_finite_upper_bound(
            energies=ion.total.x[:2], differential_values=below, upper_energy_bound=ion.total.x[1],
        )
        assert integral[0] - integral[2] == pytest.approx(partial[0], rel=1e-12, abs=0)


def test_gost_gcr_source_spectra_include_akl_for_supported_hze_ions() -> None:
    energy_grid = (10.0, 20.0)
    nek_wolf = 70.0
    akl_time = 2.0
    result = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=energy_grid,
        solar_state=_gost_state(),
        nek_wolf_number=nek_wolf,
        akl_years_from_cycle_start=akl_time,
        symbols=("He",),
    )

    ion = result.ion("He")
    main_parameters = get_gost_gcr_ion_parameters()["He"]
    nek_parameters = get_ost_nek_parameter(2)
    assert nek_parameters is not None
    akl_parameters = get_ost_akl_parameters()["He"]

    expected_total: list[float] = []
    expected_akl: list[float] = []

    for energy_mev in energy_grid:
        main = main_gcr_directional_m2_gev_to_omnidirectional_cm2_mev(
            gost_main_gcr_differential_flux_directional_m2_s_sr_gev(
                kinetic_energy_gev_per_nucleon=mev_per_nucleon_to_gev_per_nucleon(
                    energy_mev,
                ),
                parameters=main_parameters,
                solar_state=_gost_state(),
            )
        )
        nek = ost_nek_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
            kinetic_energy_mev_per_nucleon=energy_mev,
            parameters=nek_parameters,
            wolf_number=nek_wolf,
        )
        akl = ost_akl_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
            kinetic_energy_mev_per_nucleon=energy_mev,
            parameters=akl_parameters,
            years_from_cycle_start=akl_time,
        )
        expected_akl.append(akl)
        expected_total.append(main + nek + akl)

    assert ion.akl.y == pytest.approx(tuple(expected_akl))
    assert ion.total.y == pytest.approx(tuple(expected_total))


def test_ost_gcr_source_spectra_build_total_from_ost_main_and_low_energy_components() -> None:
    energy_grid = (10.0, 100.0)
    nek_wolf = 60.0
    akl_time = 2.0
    result = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=energy_grid,
        solar_state=_ost_state(),
        nek_wolf_number=nek_wolf,
        akl_years_from_cycle_start=akl_time,
        symbols=("O",),
    )

    ion = result.ion("O")
    main_parameters = get_ost_gcr_ion_parameters()["O"]
    nek_parameters = get_ost_nek_parameter(8)
    assert nek_parameters is not None
    akl_parameters = get_ost_akl_parameters()["O"]

    expected_total: list[float] = []

    for energy_mev in energy_grid:
        main = low_energy_directional_cm2_mev_to_omnidirectional_cm2_mev(
            ost_main_gcr_differential_flux_directional_cm2_s_sr_mev(
                kinetic_energy_gev_per_nucleon=mev_per_nucleon_to_gev_per_nucleon(
                    energy_mev,
                ),
                parameters=main_parameters,
                solar_state=_ost_state(),
            )
        )
        nek = ost_nek_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
            kinetic_energy_mev_per_nucleon=energy_mev,
            parameters=nek_parameters,
            wolf_number=nek_wolf,
        )
        akl = ost_akl_differential_flux_omnidirectional_cm2_s_mev_per_nucleon(
            kinetic_energy_mev_per_nucleon=energy_mev,
            parameters=akl_parameters,
            years_from_cycle_start=akl_time,
        )
        expected_total.append(main + nek + akl)

    assert ion.total.y == pytest.approx(tuple(expected_total))


def test_source_spectra_use_radar_gcr_differential_flux_contract() -> None:
    result = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0, 100.0),
        solar_state=_gost_state(),
        nek_wolf_number=70.0,
        akl_years_from_cycle_start=2.0,
        symbols=("H", "Fe"),
    )

    proton = result.ion("H")
    hze = result.ion("Fe")

    assert result.model == GOST_GCR_SOURCE_SPECTRA_MODEL
    assert proton.particle is Particle.PROTON
    assert hze.particle is Particle.HZE

    for spectrum in proton.all_spectra:
        assert spectrum.x_unit is Unit.MEV
        assert spectrum.y_unit is Unit.DIFFERENTIAL_FLUX
        assert spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUX
        assert spectrum.source is RadiationSource.GCR

    for spectrum in hze.all_spectra:
        assert spectrum.x_unit is Unit.MEV_PER_NUCLEON
        assert spectrum.y_unit is Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
        assert spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUX
        assert spectrum.source is RadiationSource.GCR

    assert len(result.total_spectra) == 2
    assert result.total_spectra == (proton.total, hze.total)


def test_source_spectra_return_zero_low_energy_components_when_not_applicable() -> None:
    result = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0, 100.0),
        solar_state=_ost_state(),
        nek_wolf_number=60.0,
        akl_years_from_cycle_start=2.0,
        symbols=("U",),
    )

    ion = result.ion("U")

    assert ion.nek.y == pytest.approx((0.0, 0.0))
    assert ion.akl.y == pytest.approx((0.0, 0.0))
    assert ion.total.y == pytest.approx(ion.main.y)


def test_source_spectra_model_names_identify_components() -> None:
    result = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0,),
        solar_state=_ost_state(),
        nek_wolf_number=60.0,
        akl_years_from_cycle_start=2.0,
        symbols=("He",),
    )

    ion = result.ion("He")

    assert result.model == OST_GCR_SOURCE_SPECTRA_MODEL
    assert ion.main.model == "ost_gcr_source_outside_magnetosphere:He:main"
    assert ion.nek.model == "ost_gcr_source_outside_magnetosphere:He:nek"
    assert ion.akl.model == "ost_gcr_source_outside_magnetosphere:He:akl"
    assert ion.total.model == "ost_gcr_source_outside_magnetosphere:He:total"

    assert ion.main.completeness is SpectrumCompleteness.COMPLETE
    assert ion.akl.completeness is SpectrumCompleteness.INCOMPLETE
    assert ion.nek.completeness is SpectrumCompleteness.INCOMPLETE
    assert ion.total.completeness is SpectrumCompleteness.INCOMPLETE
    assert ion.nek.incomplete_reasons == (OST_NEK_HE_BC_INCOMPLETE_REASON,)
    assert ion.akl.incomplete_reasons == (OST_AKL_CONVENTIONS_INCOMPLETE_REASON,)
    assert set(ion.total.incomplete_reasons) == {
        OST_NEK_HE_BC_INCOMPLETE_REASON,
        OST_AKL_CONVENTIONS_INCOMPLETE_REASON,
    }


def test_nek_normalization_and_he_correction_are_shared_and_traceable() -> None:
    """V.10–V.12 span the source grid, including the two ions above Fe in V.2."""
    grid = (1.0, 10.0, 30.0, 100.0, 300.0, 100_000.0)
    symbols = ("H", "He", "Co", "Ni")
    wolf = 107.4
    ost = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=grid, solar_state=_ost_state(),
        nek_wolf_number=wolf, akl_years_from_cycle_start=2.0, symbols=symbols,
    )
    gost = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=grid, solar_state=_gost_state(),
        nek_wolf_number=wolf, akl_years_from_cycle_start=2.0, symbols=symbols,
    )
    for source in (ost, gost):
        for ion in source.ions:
            z = ion.z
            if z == 1:
                amplitude, slope = 0.041 * exp(0.0257 * wolf), 3.5
            elif z == 2:
                amplitude, slope = 0.036 * exp(0.0066 * wolf), 2.45
            else:
                amplitude = 0.00023 * exp(-0.18 * z + 0.0164 * exp(0.05 * z) * wolf)
                slope = 2.47 + 0.17 * sqrt(z) - (0.016 - 0.03 / sqrt(z)) * wolf
            assert set(grid).issubset(ion.nek.x)
            expected = tuple(amplitude * e ** -slope for e in ion.nek.x)
            assert ion.nek.y == pytest.approx(expected, rel=3e-14, abs=0)
            for spectrum in ion.all_spectra:
                trace = dict(spectrum.transformation_chain[0].parameters)
                has_nek = spectrum is ion.nek or spectrum is ion.total
                if has_nek:
                    assert trace["ost_nek_angular_conversion"] == "already_omnidirectional"
                else:
                    assert "ost_nek_angular_conversion" not in trace
                corrected = has_nek and ion.symbol == "He"
                assert (OST_NEK_HE_BC_INCOMPLETE_REASON in spectrum.incomplete_reasons) == corrected
                if corrected:
                    assert spectrum.completeness is SpectrumCompleteness.INCOMPLETE
                    assert float(trace["ost_nek_he_bc_printed"]) == 0.066
                    assert float(trace["ost_nek_he_bc_used"]) == 0.0066
                    assert trace["ost_nek_he_bc_validation_status"] == "engineering_correction"
                else:
                    assert not any(key.startswith("ost_nek_he_bc_") for key in trace)


@pytest.mark.parametrize("time", (2.0, 6.0))
@pytest.mark.parametrize("symbol", ("He", "C", "N", "O", "Ne", "Ar"))
def test_akl_assumptions_mark_only_akl_and_total_for_contributing_ions(
    symbol: str,
    time: float,
) -> None:
    result = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0, 100.0),
        solar_state=_ost_state(),
        nek_wolf_number=60.0,
        akl_years_from_cycle_start=time,
        symbols=(symbol,),
    )
    ion = result.ion(symbol)
    for spectrum in (ion.akl, ion.total):
        assert spectrum.completeness is SpectrumCompleteness.INCOMPLETE
        assert OST_AKL_CONVENTIONS_INCOMPLETE_REASON in spectrum.incomplete_reasons
        assert OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON not in spectrum.incomplete_reasons
        metadata = dict(spectrum.transformation_chain[0].parameters)
        assert metadata["ost_akl_conventions_status"] == "engineering_interpretation"
        assert metadata["ost_akl_printed_flux_units"] == "cm^-2 s^-1 MeV^-1"
        assert metadata["ost_akl_assumed_input_flux_units"] == (
            "cm^-2 s^-1 (MeV/nucleon)^-1"
        )
        assert metadata["ost_akl_angular_conversion"] == "already_omnidirectional"
        assert metadata["ost_akl_energy_policy"] == "source_grid_without_cutoff"
        assert metadata["angular_conversion"] == (
            "already_omnidirectional" if spectrum is ion.akl else "sum_of_omnidirectional_components"
        )
        assert metadata["ost_akl_assumed_time_unit"] == "years"
        assert metadata["ost_akl_time_policy"] == "engineering_nearest_11y_cycle_boundary_v1"
        assert float(metadata["ost_akl_years_from_cycle_start"]) == time
        effective = 2.0 if time == 2.0 else 5.0
        assert float(metadata["ost_akl_effective_years"]) == effective
        assert float(metadata["ost_akl_gamma"]) == pytest.approx(0.15 - 4.5e-5 * effective**4.6)
        assert metadata["ost_akl_gamma_zeroing_guard_active"] == "false"
    for spectrum in (ion.main, ion.nek):
        assert dict(spectrum.transformation_chain[0].parameters)["angular_conversion"] == (
            "directional_times_4pi" if spectrum is ion.main else "already_omnidirectional"
        )
        assert OST_AKL_CONVENTIONS_INCOMPLETE_REASON not in spectrum.incomplete_reasons
        assert OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON not in spectrum.incomplete_reasons
        assert not any(
            key.startswith("ost_akl_") for key, _ in spectrum.transformation_chain[0].parameters
        )
    assert ion.main.completeness is SpectrumCompleteness.COMPLETE
    assert ion.nek.completeness is (
        SpectrumCompleteness.INCOMPLETE if symbol == "He" else SpectrumCompleteness.COMPLETE
    )
    assert ion.total.y == pytest.approx(
        tuple(sum(values) for values in zip(ion.main.y, ion.nek.y, ion.akl.y, strict=True))
    )
    assert all(value > 0.0 for value in ion.akl.y)


@pytest.mark.parametrize("time", (0.0, 0.5, 5.5, 6.0, 10.5, 11.0, 11.5, 21.5))
def test_akl_time_policy_is_shared_by_ost_and_gost_but_not_main_or_nek(time: float) -> None:
    grid = (10.0, 30.0)
    symbols = ("He", "C", "N", "O", "Ne", "Ar")
    gost = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=grid,
        solar_state=_gost_state(),
        nek_wolf_number=100.0,
        akl_years_from_cycle_start=time,
        symbols=symbols,
    )
    effective = min(abs(time - minimum) for minimum in (0, 11, 22))
    ost = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=grid,
        solar_state=_ost_state(),
        nek_wolf_number=60.0,
        akl_years_from_cycle_start=effective,
        symbols=symbols,
    )
    for symbol in symbols:
        ion = gost.ion(symbol)
        assert ion.akl.y == ost.ion(symbol).akl.y
        assert ion.nek.y != ost.ion(symbol).nek.y
        metadata = dict(ion.total.transformation_chain[0].parameters)
        assert float(metadata["ost_akl_years_from_cycle_start"]) == time
        assert float(metadata["ost_akl_effective_years"]) == effective
        for component in (ion.main, ion.nek):
            assert "ost_akl_time_policy" not in dict(component.transformation_chain[0].parameters)


@pytest.mark.parametrize("time", (2.0, 6.0))
def test_no_akl_contribution_has_no_akl_assumption_blocker(time: float) -> None:
    result = calculate_ost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0,),
        solar_state=_ost_state(),
        nek_wolf_number=60.0,
        akl_years_from_cycle_start=time,
        symbols=("H", "Fe", "U"),
    )
    for ion in result.ions:
        assert ion.akl.y == (0.0,)
        for spectrum in ion.all_spectra:
            assert spectrum.completeness is SpectrumCompleteness.COMPLETE
            assert spectrum.incomplete_reasons == ()
            assert not any(
                key.startswith("ost_akl_") for key, _ in spectrum.transformation_chain[0].parameters
            )


def test_experimental_gost_retains_hybrid_reason_and_localizes_akl_reasons() -> None:

    result = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0,),
        solar_state=_gost_state(),
        nek_wolf_number=60.0,
        akl_years_from_cycle_start=6.0,
        symbols=("H", "He", "C"),
    )
    for ion in result.ions:
        for spectrum in ion.all_spectra:
            assert GOST_GCR_HYBRID_INCOMPLETE_REASON in spectrum.incomplete_reasons
            has_akl = ion.symbol != "H" and spectrum in (ion.akl, ion.total)
            assert (OST_AKL_CONVENTIONS_INCOMPLETE_REASON in spectrum.incomplete_reasons) == has_akl
            assert OST_AKL_GAMMA_GUARD_INCOMPLETE_REASON not in spectrum.incomplete_reasons


def test_gcr_source_spectra_units_note_documents_all_three_components() -> None:
    assert "4*pi*1e-7" in GCR_SOURCE_SPECTRA_UNITS_NOTE
    assert "cm^-2 s^-1 (MeV/nucleon)^-1" in GCR_SOURCE_SPECTRA_UNITS_NOTE
    assert "NEK and AKL are already omnidirectional" in GCR_SOURCE_SPECTRA_UNITS_NOTE


@pytest.mark.parametrize(
    "energy_grid",
    [
        (),
        (0.0,),
        (-1.0,),
        (10.0, 10.0),
        (20.0, 10.0),
        (nan,),
        (inf,),
    ],
)
def test_source_spectra_reject_bad_energy_grid(
    energy_grid: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="energy grid"):
        calculate_gost_gcr_source_spectra_outside_magnetosphere(
            energy_grid_mev_per_nucleon=energy_grid,
            solar_state=_gost_state(),
            nek_wolf_number=70.0,
            akl_years_from_cycle_start=2.0,
            symbols=("H",),
        )


def test_source_spectra_reject_unknown_symbol() -> None:
    with pytest.raises(ValueError, match="Unknown GCR ion symbol"):
        calculate_gost_gcr_source_spectra_outside_magnetosphere(
            energy_grid_mev_per_nucleon=(10.0,),
            solar_state=_gost_state(),
            nek_wolf_number=70.0,
            akl_years_from_cycle_start=2.0,
            symbols=("Xx",),
        )


@pytest.mark.parametrize("bad_value", [-1.0, nan, inf])
def test_source_spectra_reject_bad_low_energy_state(
    bad_value: float,
) -> None:
    with pytest.raises(ValueError, match="finite|non-negative"):
        calculate_gost_gcr_source_spectra_outside_magnetosphere(
            energy_grid_mev_per_nucleon=(10.0,),
            solar_state=_gost_state(),
            nek_wolf_number=bad_value,
            akl_years_from_cycle_start=2.0,
            symbols=("H",),
        )

    with pytest.raises(ValueError, match="finite|non-negative"):
        calculate_gost_gcr_source_spectra_outside_magnetosphere(
            energy_grid_mev_per_nucleon=(10.0,),
            solar_state=_gost_state(),
            nek_wolf_number=70.0,
            akl_years_from_cycle_start=bad_value,
            symbols=("H",),
        )


def test_source_spectra_ion_lookup_rejects_missing_symbol() -> None:
    result = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0,),
        solar_state=_gost_state(),
        nek_wolf_number=70.0,
        akl_years_from_cycle_start=2.0,
        symbols=("H",),
    )

    with pytest.raises(KeyError, match="do not contain"):
        result.ion("Fe")


def test_default_source_spectra_cover_all_gcr_elements() -> None:
    result = calculate_gost_gcr_source_spectra_outside_magnetosphere(
        energy_grid_mev_per_nucleon=(10.0,),
        solar_state=_gost_state(),
        nek_wolf_number=70.0,
        akl_years_from_cycle_start=2.0,
    )

    assert len(result.ions) == 92
    assert result.ions[0].symbol == "H"
    assert result.ions[-1].symbol == "U"
