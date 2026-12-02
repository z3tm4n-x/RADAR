from dataclasses import replace
from math import nextafter

import pytest

from radar.core.products import SpectrumProduct
from radar.core.spectra import Spectrum1D
from radar.core.types import (
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.dose.constants import MEV_PER_MG_TO_MEV_PER_G, MEV_TO_RAD
from radar.dose.proton import ProtonDoseDomainError, calculate_proton_dose_from_shielded_fluence
from radar.dose.proton_support import assess_proton_dose_support
from radar.shielding.proton_si_let import ProtonSiLetTable

FACTOR = MEV_PER_MG_TO_MEV_PER_G * MEV_TO_RAD


def _product(
    edges: tuple[float, ...],
    centers: tuple[float, ...],
    y: tuple[float, ...],
    source: RadiationSource = RadiationSource.SEP,
) -> SpectrumProduct:
    return SpectrumProduct(
        RadiationProductKind.MISSION_FLUENCE,
        Spectrum1D(
            x=centers,
            y=y,
            y_unit=Unit.DIFFERENTIAL_FLUENCE,
            x_unit=Unit.MEV,
            source=source,
            particle=Particle.PROTON,
            quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
            ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
            bin_edges=edges,
            model=f"model+{source.value}_proton_al_shielding_primary_survival_secondary",
        ),
    )


def _table(energies: tuple[float, ...], slope: float = 1.0) -> ProtonSiLetTable:
    e = tuple(slope * x for x in energies)
    return ProtonSiLetTable(energies, tuple(x + 7 for x in e), e, (7.0,) * len(e))


def test_centres_inside_are_not_evidence_of_positive_bin_edge_support() -> None:
    p = _product((1.0, 3.0, 7.0), (2.0, 4.0), (3.0, 2.0))
    si = _table((2.0, 4.0))
    r = assess_proton_dose_support(p, table=si)
    assert r.positive_center_domain_mev == (2.0, 4.0)
    assert r.positive_centers_outside == 0
    assert r.positive_domain_mev == (1.0, 7.0)
    assert r.positive_bins == r.positive_bins_partly_covered == 2
    assert r.positive_bins_wholly_outside == 0
    assert r.has_uncovered_positive_fluence
    assert (r.fluence_below_cm2, r.fluence_covered_cm2, r.fluence_above_cm2) == (3.0, 5.0, 6.0)
    assert r.fluence_total_cm2 == 14.0
    # 3 * (3-2) * S_e(2) + 2 * (4-3) * S_e(4). Not S_total or S_n.
    assert r.covered_dose_rad == pytest.approx((6.0 + 8.0) * FACTOR)
    with pytest.raises(ProtonDoseDomainError, match="positive-fluence bin edge") as err:
        calculate_proton_dose_from_shielded_fluence(p, table=si)
    assert err.value.energy_mev == 1.0


def test_underflow_in_weight_does_not_hide_uncovered_positive_bin() -> None:
    e = (1.0, 1.000000000000001, 2.0)
    tiny = nextafter(0.0, 1.0)
    p = _product(e, (1.0000000000000004, 1.5), (tiny, 1.0))
    r = assess_proton_dose_support(p, table=_table((e[1], e[2])))
    assert r.fluence_below_cm2 == 0.0  # underflows in binary64
    assert r.has_uncovered_positive_fluence and r.positive_bins_wholly_outside == 1
    with pytest.raises(ProtonDoseDomainError):
        calculate_proton_dose_from_shielded_fluence(p, table=_table((e[1], e[2])))


@pytest.mark.parametrize("source", tuple(RadiationSource))
def test_all_supported_agrees_with_existing_dose_and_zero_tails_do_not_block(
    source: RadiationSource,
) -> None:
    p = _product((0.1, 1.0, 3.0, 5.0, 10.0), (0.5, 2.0, 4.0, 7.0), (0.0, 4.0, 9.0, 0.0), source)
    r = assess_proton_dose_support(p, table=_table((1.0, 5.0)))
    assert r.positive_bins == 2 and r.positive_domain_mev == (1.0, 5.0)
    assert r.spectrum_domain_mev == (0.1, 10.0)
    assert not r.has_uncovered_positive_fluence
    assert r.fluence_total_cm2 == r.fluence_covered_cm2 == 26.0
    reference = (4 * 2 * 2 + 9 * 4 * 2) * FACTOR
    assert r.covered_dose_rad == pytest.approx(reference)
    assert calculate_proton_dose_from_shielded_fluence(
        p, table=_table((1.0, 5.0))
    ).dose_rad == pytest.approx(reference)


def test_partial_bin_can_be_evaluated_when_center_is_outside_on_common_support() -> None:
    p = _product((1.0, 5.0, 9.0), (2.0, 8.0), (4.0, 2.0))
    si1, si2 = _table((3.0, 8.0)), _table((1.0, 6.0), slope=2.0)
    r1, r2 = (assess_proton_dose_support(p, table=t, window_mev=(3.0, 6.0)) for t in (si1, si2))
    assert r1.positive_centers_outside == r2.positive_centers_outside == 2
    for r in (r1, r2):
        assert (r.fluence_below_cm2, r.fluence_covered_cm2, r.fluence_above_cm2) == (8.0, 10.0, 6.0)
        assert r.integration_window_mev == (3.0, 6.0)
    # Supported fragment midpoints 4.0, 5.5 have weights 8 and 2.
    assert r1.covered_dose_rad == pytest.approx(43.0 * FACTOR)
    assert r2.covered_dose_rad == pytest.approx(86.0 * FACTOR)


@pytest.mark.parametrize("y", [0.0, 3.0])
def test_disjoint_or_endpoint_touch_never_invents_zero_for_missing_support(y: float) -> None:
    p = _product((1.0, 2.0), (1.5,), (y,))
    table = _table((2.0, 4.0))
    r = assess_proton_dose_support(p, table=table)
    assert r.fluence_covered_cm2 == 0 and r.fluence_below_cm2 == y
    if y:
        assert r.covered_dose_rad is None and r.has_uncovered_positive_fluence
        with pytest.raises(ProtonDoseDomainError):
            calculate_proton_dose_from_shielded_fluence(p, table=table)
    else:
        assert r.covered_dose_rad == 0 and not r.has_uncovered_positive_fluence
        assert r.positive_domain_mev is None and r.positive_center_domain_mev is None
        assert calculate_proton_dose_from_shielded_fluence(p, table=table).dose_rad == 0


@pytest.mark.parametrize("window", [(2.0, 2.0), (0.0, 3.0), (2.0, 11.0), (2.0, float("nan"))])
def test_common_window_must_be_contained(window: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="within the table support"):
        assess_proton_dose_support(
            _product((1.0, 3.0), (2.0,), (5.0,)), table=_table((1.0, 10.0)), window_mev=window
        )


def test_legacy_point_samples_are_not_declared_real_histogram_support() -> None:
    p = _product((0.5, 2.0, 8.0), (1.0, 4.0), (10.0, 0.0))
    points = replace(
        p,
        spectrum=replace(
            p.spectrum, bin_edges=None, ordinate_basis=SpectrumOrdinateBasis.POINT_SAMPLE
        ),
    )
    with pytest.raises(ValueError, match="explicit BIN_AVERAGE"):
        assess_proton_dose_support(points, table=_table((1.0, 1.5)))
    # Preserve the historical centre sample with implicit width, without
    # calling stopping at the outside zero or claiming the width is covered.
    dose = calculate_proton_dose_from_shielded_fluence(points, table=_table((1.0, 1.5)))
    assert dose.dose_rad == pytest.approx(10 * 1.5 * FACTOR)


def test_unrepresentably_large_fluence_is_not_published() -> None:
    product = _product((1.0, 2.0, 3.0), (1.5, 2.5), (1e308, 1e308))
    with pytest.raises(ValueError, match="Non-finite dose-support integral"):
        assess_proton_dose_support(product, table=_table((1.0, 4.0)))
