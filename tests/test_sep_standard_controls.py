"""Stage 4.2: replay the audited SEP tables and formulas before geomagnetic access."""

from itertools import product
from math import exp, inf, log, nextafter
from pathlib import Path

import pytest

from radar.sep.event_count import (
    SepEventCountPolicy,
    WolfNumberVersion,
    calculate_sep_expected_events,
)
from radar.sep.hze_spectrum import (
    load_ost_sep_hze_ion_records,
    ost_sep_hze_coefficients_from_proton,
)
from radar.sep.proton_spectrum import (
    SepProtonCoefficientRecord,
    SepProtonSpectrumCoefficients,
    SepProtonSpectrumProduct,
    evaluate_sep_proton_spectrum_value,
    load_sep_proton_coefficient_records,
    lookup_sep_proton_coefficients_exact,
    lookup_sep_proton_coefficients_interpolated,
)

_DATA = Path("src/radar/data/normative")
_OST = "ost_134_1044_2007"
_GOST = "gost_r_25645_165_2025"
_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
_Q = (0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9)
_DASHES = {(1, 0.9), (1, 0.75), (2, 0.9)}  # both fluence and peak


def _records(model: str) -> tuple[SepProtonCoefficientRecord, ...]:
    return load_sep_proton_coefficient_records(_DATA / "sep_protons" / f"{model}_coefficients.csv")


def _p2(energy: float) -> float:
    # Appendix B uses 938 MeV, not the shared high-precision proton mass.
    return energy * (energy + 1876.0)


def _reference(energy: float, coeff: SepProtonSpectrumCoefficients) -> float:
    # Evaluate in log ratios, independently of RADAR's p(E) and power functions.
    knee = coeff.break_energy_mev
    slope = (
        coeff.gamma1 * log(energy / knee)
        if energy < knee else coeff.gamma2 * log(_p2(energy) / _p2(knee))
    )
    return 10**coeff.log10_c * exp(-slope)


def test_only_fluence_knee_differs_between_audited_tables() -> None:
    def cells(model: str) -> dict[tuple[str, str, int, float], float | None]:
        values = {
            (r.product.value, r.parameter.value, r.event_count, r.probability): r.value
            for r in _records(model)
        }
        assert len(values) == 560
        assert sum(v is None for v in values.values()) == 24
        return values

    ost, gost = cells(_OST), cells(_GOST)
    assert ost.keys() == gost.keys()
    assert {key: (v, gost[key]) for key, v in ost.items() if v != gost[key]} == {
        ("fluence", "break_energy_mev", 1, 0.5): (9.175, 9.715),
    }


@pytest.mark.parametrize("model", (_OST, _GOST))
def test_all_tabular_spectra_and_both_branches(model: str) -> None:
    records = _records(model)
    comparisons = rejected = 0
    for kind, n, q in product(SepProtonSpectrumProduct, _COUNTS, _Q):
        if (n, q) in _DASHES:
            for lookup in (
                lookup_sep_proton_coefficients_exact,
                lookup_sep_proton_coefficients_interpolated,
            ):
                with pytest.raises(ValueError, match="unavailable"):
                    lookup(records, model=model, product=kind, event_count=n, probability=q)
            rejected += 1
            continue
        exact = lookup_sep_proton_coefficients_exact(
            records, model=model, product=kind, event_count=n, probability=q,
        )
        coeff = lookup_sep_proton_coefficients_interpolated(
            records, model=model, product=kind, event_count=n, probability=q,
        )
        assert coeff == exact
        knee = exact.break_energy_mev
        for energy in (1.0, 0.8 * knee, knee, 1.2 * knee, 100.0, 1000.0, 10000.0):
            expected = _reference(energy, exact)
            actual = evaluate_sep_proton_spectrum_value(energy, coeff)
            assert actual == pytest.approx(expected, rel=1e-14, abs=0), (kind, n, q, energy)
            comparisons += 1
    assert (comparisons, rejected) == (134 * 7, 6)


@pytest.mark.parametrize("model", (_OST, _GOST))
@pytest.mark.parametrize("kind", tuple(SepProtonSpectrumProduct))
def test_table_edges_and_missing_corners(model: str, kind: SepProtonSpectrumProduct) -> None:
    # The low-level table extent does not grant OST profile validity outside [0.01, 0.5].
    records = _records(model)
    for q in (nextafter(0.001, 0.0), nextafter(0.9, inf)):
        for lookup in (
            lookup_sep_proton_coefficients_exact,
            lookup_sep_proton_coefficients_interpolated,
        ):
            with pytest.raises(ValueError, match="outside"):
                lookup(records, model=model, product=kind, event_count=8, probability=q)
    # Every edge and rectangle adjacent to a dash, including 2D interpolation.
    for n, q in (
        (1, 0.625), (1, 0.825), (2, 0.825), (1.5, 0.75), (1.5, 0.9), (3, 0.9),
        (1.5, 0.625), (1.5, 0.825), (3, 0.825),
        # A nonzero weight on an unavailable corner must never be rounded away.
        (1, nextafter(0.5, inf)), (2, nextafter(0.75, inf)),
        (nextafter(4.0, 0.0), 0.9), (nextafter(2.0, 0.0), 0.75),
    ):
        with pytest.raises(ValueError, match="unavailable"):
            lookup_sep_proton_coefficients_interpolated(
                records, model=model, product=kind, event_count=n, probability=q,
            )
    for n, q in (
        (1, nextafter(0.5, 0.0)), (2, nextafter(0.75, 0.0)),
        (nextafter(4.0, inf), 0.9), (nextafter(2.0, inf), 0.75),
    ):
        lookup_sep_proton_coefficients_interpolated(
            records, model=model, product=kind, event_count=n, probability=q,
        )


@pytest.mark.parametrize(("policy", "scale", "factor"), (
    (SepEventCountPolicy.OST_134_1044_2007, WolfNumberVersion.W1_0_IMPLICIT, 0.0135),
    (SepEventCountPolicy.GOST_R_25645_165_2025_W1_0, WolfNumberVersion.W1_0, 0.0130),
    (SepEventCountPolicy.GOST_R_25645_165_2025_W2_0, WolfNumberVersion.W2_0, 0.00925),
))
def test_monthly_event_count_scales(
    policy: SepEventCountPolicy, scale: WolfNumberVersion, factor: float,
) -> None:
    # Synthetic W values exercise each policy separately, not a W1 -> W2 conversion.
    for years in (1, 5):
        monthly = (0.0, 37.5, 112.5) * (4 * years)
        result = calculate_sep_expected_events(monthly, policy)
        assert result.wolf_number_version is scale
        assert result.months == 12 * years
        assert result.coefficient == factor
        assert result.expected_events == pytest.approx(factor * 600 * years, rel=1e-14, abs=0)


def test_ost_b3_to_b6_for_all_b9_ions_and_tabulated_proton_products() -> None:
    records = _records(_OST)
    ions = load_ost_sep_hze_ion_records(_DATA / "sep_hze/ost_134_1044_2007_b9.csv")
    assert {ion.z for ion in ions} == set(range(2, 29))
    assert sum(ion.relative_abundance > 0 for ion in ions) == 24
    for kind, n, q in product(SepProtonSpectrumProduct, _COUNTS, _Q):
        if (n, q) in _DASHES:
            continue
        p = lookup_sep_proton_coefficients_exact(
            records, model=_OST, product=kind, event_count=n, probability=q,
        )
        for ion in ions:
            h = ost_sep_hze_coefficients_from_proton(proton_coefficients=p, ion=ion)
            # B.5 stays at 1.34. Only B.6 uses the agreed engineering correction.
            g1, g2 = 1.34 * p.gamma1**0.57, 1.68 * p.gamma2**0.62
            knee = p.break_energy_mev / ion.mass_to_charge
            assert (h.gamma1, h.gamma2, h.break_energy_mev_per_nucleon) == (g1, g2, knee)
            log_ratio = (
                p.gamma2 * log(_p2(p.break_energy_mev) / _p2(30.0))
                + g2 * log(_p2(30.0) / _p2(knee))
            )
            expected = ion.relative_abundance * 10**p.log10_c * exp(log_ratio)
            assert h.c == pytest.approx(expected, rel=1e-14, abs=0), (kind, n, q, ion.symbol)
