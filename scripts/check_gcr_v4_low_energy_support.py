"""Separate a GCR source-domain extension from a change of the He exit window.

Replays the static-state, one-year control in test_gcr_upper_domain, not an
orbital benchmark. Prints diagnostic JSON; neither grid is a physical cutoff.
"""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import asdict, dataclass
from math import fsum

from radar.core.project import MissionConfig
from radar.core.spectra import Spectrum1D
from radar.core.spectrum_ops import integrate_differential_spectrum_finite_upper_bound
from radar.core.types import RadiationProductKind, SpectrumQuantity
from radar.gcr.components import OstGcrSolarState
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.gcr.parameters import get_ost_nek_parameter
from radar.gcr.shielding import calculate_gcr_hze_shielding_spectrum
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.shielding.resources import load_normative_shielding_tables

_IONS = ("H", "He", "Si", "Fe")
_AL = 0.01
_STATIC_NEK_W = 60.0
_UPPER_ENERGY = 100_000.0


def _reference_grid() -> tuple[float, ...]:
    # Pin the 81-centre control from c3215f8; do not silently use a future
    # change of the production density for this historical domain experiment.
    knots = (1., 3., 10., 30., 100., 300., 1000., 3000., 10_000., 30_000., 10.**4.9)
    centers: list[float] = []
    for lower, upper in zip(knots, knots[1:]):
        ratio = (upper / lower) ** (1 / 8)
        centers.extend(lower * ratio**i for i in range(8))
    return (*centers, knots[-1])


@dataclass(frozen=True)
class SourceSlice:
    symbol: str
    identical_samples_on_common_nodes: bool
    baseline_fluence: float
    extended_fluence: float
    extended_fluence_above_original_threshold: float
    added_fraction_of_extended: float
    nek_fraction_at_original_threshold: float
    nek_exponent_at_static_wolf_number: float


@dataclass(frozen=True)
class HeliumAlSlice:
    original_exit_min: float
    extended_exit_min: float
    incident_at_original_exit_min: float
    incident_at_extended_exit_min: float
    original_native_fluence: float
    extended_native_fluence: float
    independently_integrated_added_exit_band: float
    extended_fluence_above_original_exit_min: float
    first_common_bin_edge: float
    identical_common_bin_edges: bool
    identical_common_bin_averages: bool


def _linear_integral(s: Spectrum1D, lo: float, hi: float) -> float:
    """Trapezoids on all interior source knots, clipped without extrapolation."""
    if not s.x[0] <= lo < hi <= s.x[-1]:
        raise ValueError("Added exit band must map inside the represented source grid.")

    def value(x: float) -> float:
        i = bisect_right(s.x, x) - 1
        if s.x[i] == x:
            return s.y[i]
        f = (x - s.x[i]) / (s.x[i + 1] - s.x[i])
        return (1.0 - f) * s.y[i] + f * s.y[i + 1]

    knots = (lo, *(x for x in s.x if lo < x < hi), hi)
    return fsum((b - a) * (value(a) + value(b)) * 0.5 for a, b in zip(knots, knots[1:]))


def _mission(grid: tuple[float, ...]) -> tuple[OstGcrModel, dict[str, Spectrum1D]]:
    model = OstGcrModel(
        energy_grid_mev_per_nucleon=grid, symbols=_IONS,
        solar_state=OstGcrSolarState(wolf_current=60., wolf_lagged=50., wolf_min=10.,
                                     wolf_max=100., cycle_number=24, after_polarity_reversal=True),
        nek_wolf_number=_STATIC_NEK_W, akl_years_from_cycle_start=2.,
    )
    result = model.calculate(GcrModelInput(mission=MissionConfig(launch_year=2026, lifetime_years=1)))
    spectra = {
        p.spectrum.species.symbol: p.spectrum for p in result.products
        if p.spectrum.species is not None
        and p.kind is RadiationProductKind.MISSION_FLUENCE
        and p.spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
    }
    if tuple(spectra) != _IONS or model.solar_activity is not None:
        raise ValueError("Expected the historical four-ion static-state control.")
    return model, spectra


def _integrals(s: Spectrum1D) -> tuple[float, ...]:
    return integrate_differential_spectrum_finite_upper_bound(
        energies=s.x, differential_values=s.y,
        upper_energy_bound=_UPPER_ENERGY,
        context="Common source energy window, no change of the upper boundary",
    )


def diagnose() -> tuple[list[SourceSlice], HeliumAlSlice]:
    base = _reference_grid()
    alt = (10.0**-0.1, *base)
    old_model, old = _mission(base)
    _, extended = _mission(alt)
    components = old_model.calculate_source_spectra()
    sources = []
    for symbol in _IONS:
        ion = components.ion(symbol)
        pars = get_ost_nek_parameter(ion.z)
        if pars is None:
            raise ValueError(f"No NEK parameters for {symbol}.")
        original, extra = old[symbol], extended[symbol]
        if original.x != extra.x[1:]:
            raise ValueError("The energy extension must retain every original source node.")
        initial = _integrals(original)[0]
        widened, common = _integrals(extra)[:2]
        sources.append(SourceSlice(
            symbol, original.y == extra.y[1:], initial, widened, common,
            (widened - common) / widened, ion.nek.y[0] / ion.total.y[0],
            pars.ag - pars.bg * old_model.nek_wolf_number,
        ))

    tables = load_normative_shielding_tables()
    table = tables.hze_al_ranges_by_z[2]
    original_out, extended_out = (
        calculate_gcr_hze_shielding_spectrum(
            z=2, spectrum=s, tables=tables, thickness_g_cm2=_AL,
        ).spectrum for s in (old["He"], extended["He"])
    )
    a, b = original_out.bin_edges, extended_out.bin_edges
    if a is None or b is None or not b[0] < a[0]:
        raise ValueError("Expected an expanded output window with explicit bin edges.")
    b_edges = set(b)
    cut = next(e for e in a if e in b_edges)
    i, j = a.index(cut), b.index(cut)
    # Exact under the production primary CSDA relation, without slicing a
    # nonuniform bin as though its density were constant inside the bin.
    incident_a = table.energy_at_range(table.range_at_energy(a[0]) + _AL)
    incident_b = table.energy_at_range(table.range_at_energy(b[0]) + _AL)
    extra_band = _linear_integral(extended["He"], incident_b, incident_a)
    return sources, HeliumAlSlice(
        a[0], b[0], incident_a, incident_b,
        original_out.integral_conserved(), extended_out.integral_conserved(), extra_band,
        extended_out.integral_conserved() - extra_band, cut,
        a[i:] == b[j:], original_out.y[i:] == extended_out.y[j:],
    )


if __name__ == "__main__":
    source, helium = diagnose()
    print(json.dumps({
        "role": "static_control_only_not_physical_low_energy_validation",
        "source_version": OST_GCR_SOURCE_VERSION, "mission": "2026; 1 year; static W_NEK=60",
        "source_first_centres": [1.0, 10.0**-0.1], "al_g_cm2": _AL,
        "energy_unit": "MeV/nucleon", "integrated_fluence_unit": "cm^-2",
        "source": [asdict(row) for row in source], "helium_al": asdict(helium),
    }, ensure_ascii=False, indent=2, allow_nan=False))
