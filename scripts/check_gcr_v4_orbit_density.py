"""V4 OST fixed-domain convergence on the tabulated, mass-label-matched HZE subset.

Checks both statistics independently on real Stage-4 orbits. This is the ordinary
unaugmented energy grid and packaged (diagnostic) stopping branch, not CATIMA,
all-ion acceptance, or verification of the lower energy boundary.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Any

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as BASE
from radar.core.products import SpectrumProduct
from radar.core.spectra import Spectrum1D
from radar.core.types import AssessmentMode, RadiationProductKind, SpectrumLocation, SpectrumQuantity
from radar.core.units import Unit
from radar.gcr.event_grid import grid_sha256
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.gcr.parameters import get_ost_gcr_ion_parameters
from radar.gcr.penetration import apply_ost_geomagnetic_penetration_to_gcr_products
from radar.gcr.pipeline_shielding import calculate_gcr_shielding_let_products_for_thickness
from radar.gcr.shielding import _restrict_energy_spectrum_to_table_domain
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.shielding.hze_al import log_bin_edges_from_centers
from radar.shielding.hze_si_let import hze_energy_spectrum_to_let_spectrum
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.report_io import write_new_json_report
from radar.validation.source_grid_matrix import nesting_check, refine_grid
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS, STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2,
    build_stage4_reference_config,
)

VERSION = "ost_134_1044_2007_change_2_appendix_v_v4"
BASE_GRID_SHA256 = "df919f0a21a590101c3edd7c0889015273fd64239146b582d75a5abb02e64309"
DEPTHS = (0., *STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2)
FACTORS = (1, 2, 4)
KINDS = {AssessmentMode.PEAK: RadiationProductKind.MAXIMUM_FLUX,
         AssessmentMode.CUMULATIVE: RadiationProductKind.MISSION_FLUENCE}
Key = tuple[str, str, float, str, str]
Values = dict[Key, float]


def _roster(tables: ShieldingNormativeTables) -> tuple[dict[int, str], dict[str, str]]:
    matched, excluded = {}, {}
    for symbol, ion in get_ost_gcr_ion_parameters().items():
        if ion.z == 1:
            continue
        al, si = tables.hze_al_ranges_by_z.get(ion.z), tables.hze_si_let_by_z.get(ion.z)
        if al is None or si is None:
            excluded[symbol] = "missing packaged Al range or Si LET"
        elif ((al.symbol, al.mass_number) != (si.symbol, si.mass_number)
              or al.symbol != symbol or al.mass_number != round(ion.mass_number)):
            excluded[symbol] = "source integer mass label and Al/Si table identities do not match"
        else:
            matched[ion.z] = symbol
    if not {2, 26} <= matched.keys() or len(matched) + len(excluded) != 91:
        raise ValueError("Unexpected OST HZE source or stopping-table inventory.")
    return matched, excluded


def _selected(products: tuple[SpectrumProduct, ...]) -> tuple[SpectrumProduct, ...]:
    return tuple(p for p in products if p.spectrum.quantity in (
        SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX, SpectrumQuantity.DIFFERENTIAL_FLUENCE))


def _measure(s: Spectrum1D, mode: AssessmentMode, *, let: bool) -> float:
    peak = mode is AssessmentMode.PEAK
    expected_quantity = ((SpectrumQuantity.LET_DIFFERENTIAL_FLUX if peak else SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE)
                         if let else (SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if peak else SpectrumQuantity.DIFFERENTIAL_FLUENCE))
    expected_unit = ((Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE)
                     if let else (Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY if peak
                                  else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY))
    if (s.assessment_mode is not mode or s.quantity is not expected_quantity or s.y_unit != expected_unit
            or s.x_unit != (Unit.LET if let else Unit.MEV_PER_NUCLEON)
            or s.location is not SpectrumLocation.BEHIND_SHIELD):
        raise ValueError("Unexpected unit, location or assessment mode for HZE integral.")
    result = s.integral_conserved()
    if not isfinite(result) or result < 0:
        raise ValueError("Invalid represented HZE integral.")
    return result


def _level(orbit: str, orbital: tuple[SpectrumProduct, ...], tables: ShieldingNormativeTables,
           matched: dict[int, str]) -> Values:
    by_species = {(p.kind, p.spectrum.species.atomic_number): p.spectrum for p in orbital
                  if p.spectrum.species is not None}
    if (len(by_species) != len(orbital)
            or set(by_species) != {(k, z) for k in KINDS.values() for z in (1, *matched)}):
        raise ValueError("Missing or duplicate on-orbit component.")
    values = {}
    for depth in DEPTHS:
        stage = calculate_gcr_shielding_let_products_for_thickness(
            products=orbital, tables=tables, thickness_g_cm2=depth,
            include_nonelastic_survival=False, include_secondary_protons=False,
            include_mixed_let_diagnostic=False,
        )
        for mode, kind in KINDS.items():
            energies = stage.hze_by_kind[kind]
            lets = stage.let_results_by_kind[kind]
            if energies.keys() != matched.keys() or lets.hze_let_by_z.keys() != matched.keys():
                raise ValueError("Unexpected HZE output roster; no partial sum accepted silently.")
            subtotal = []
            for z, symbol in matched.items():
                s = energies[z].spectrum
                if depth == 0.:
                    old = by_species[kind, z]
                    if (s.x, s.y, s.bin_edges, s.ordinate_basis) != (
                            old.x, old.y, old.bin_edges, old.ordinate_basis):
                        raise ValueError("Zero shielding is not an exact energy identity.")
                values[orbit, mode.value, depth, "energy", symbol] = _measure(s, mode, let=False)
                subtotal.append(_measure(lets.hze_let_by_z[z], mode, let=True))
                values[orbit, mode.value, depth, "Si_LET", symbol] = subtotal[-1]
            total = _measure(lets.hze_aggregate_let, mode, let=True)
            if not isclose(fsum(subtotal), total, rel_tol=1e-12, abs_tol=0.):
                raise ValueError("HZE-only LET aggregate differs from the sum of its contributions.")
            values[orbit, mode.value, depth, "Si_LET", "matched_subset_sum"] = total
    return values


def _comparisons(levels: list[Values]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(levels) != 3 or not levels[0] or not (levels[0].keys() == levels[1].keys() == levels[2].keys()):
        raise ValueError("Require three identical nonempty result rosters.")
    rows: list[dict[str, Any]] = []
    for key in sorted(levels[0]):
        v = tuple(level[key] for level in levels)
        if any(not isfinite(y) or y < 0 for y in v):
            raise ValueError("Invalid represented integral.")
        changes = [abs(coarse - fine) / fine if fine > 0 else None
                   for coarse, fine in zip(v, v[1:])]
        if any(d is not None and not isfinite(d) for d in changes):
            raise ValueError("Nonfinite relative change.")
        states = [("zero_reference" if d is None else "below_1pct" if d < 0.01 else "exceeds_or_equals_1pct")
                  for d in changes]
        rows.append(dict(zip(("orbit", "mode", "Al_g_cm2", "axis", "component"), key, strict=True))
                    | {"integrals": list(v), "changes_relative_to_fine": changes, "states": states})
    summary = []
    for i, pair in enumerate(("81_to_161", "161_to_321")):
        positive = [r for r in rows if r["changes_relative_to_fine"][i] is not None]
        worst = max(positive, key=lambda r: r["changes_relative_to_fine"][i], default=None)
        counts = {s: sum(r["states"][i] == s for r in rows)
                  for s in ("below_1pct", "exceeds_or_equals_1pct", "zero_reference")}
        summary.append({"pair": pair, **counts, "worst": None if worst is None else {
            k: worst[k] for k in ("orbit", "mode", "Al_g_cm2", "axis", "component")
        } | {"relative_change": worst["changes_relative_to_fine"][i]}})
    return rows, summary


def _fixed_interval_integral(x: tuple[float, ...], y: tuple[float, ...], low: float, high: float) -> float:
    """Analytic integral of the linear source interpolant on a fixed common interval."""
    if not (x[0] <= low < high <= x[-1]):
        raise ValueError("Cannot extrapolate to establish the check interval.")
    terms = []
    for a, b, ya, yb in zip(x, x[1:], y, y[1:]):
        left, right = max(a, low), min(b, high)
        if right > left:
            slope = (yb - ya) / (b - a)
            terms.append(.5 * (2 * ya + ((left - a) + (right - a)) * slope) * (right - left))
    return fsum(terms)


def zero_let_probe() -> dict[str, Any]:
    """Isolate which step changes the LEO Fe/He represented LET count at Al=0."""
    if OST_GCR_SOURCE_VERSION != VERSION or grid_sha256(BASE) != BASE_GRID_SHA256:
        raise ValueError("Replay requires the v4 source and pinned 81-node base grid.")
    tables = load_normative_shielding_tables()
    matched, _ = _roster(tables)
    config = build_stage4_reference_config(next(s for s in STAGE4_REFERENCE_SCENARIOS if s.name == "LEO"),
                                           AssessmentMode.CUMULATIVE)
    solar = build_calculation_solar_activity(config)
    # Wider than every mapped deposit in these two ions. Test the coverage, do not assume it.
    fixed_let = tuple(10**(p / 8) for p in range(-72, 33))
    fixed_let_edges = log_bin_edges_from_centers(fixed_let)
    grids = [refine_grid(BASE, 2), refine_grid(BASE, 4)]
    grids.append(refine_grid(grids[-1], 2))
    rows = []
    for grid in grids:
        model = OstGcrModel(energy_grid_mev_per_nucleon=grid, symbols=("H", *matched.values()), solar_activity=solar)
        orbital = _selected(apply_ost_geomagnetic_penetration_to_gcr_products(
            config=config, products=model.calculate(GcrModelInput(config.mission, solar)).products).products)
        stage = calculate_gcr_shielding_let_products_for_thickness(
            products=orbital, tables=tables, thickness_g_cm2=0., include_nonelastic_survival=False,
            include_secondary_protons=False, include_mixed_let_diagnostic=False)
        for mode, kind in KINDS.items():
            for z in (2, 26):
                s = stage.hze_by_kind[kind][z].spectrum
                si = tables.hze_si_let_by_z[z]
                bounds = (max(s.x[0], si.energy_mev_per_nucleon[0]), min(s.x[-1], si.energy_mev_per_nucleon[-1]))
                restricted = _restrict_energy_spectrum_to_table_domain(
                    s, minimum_energy=si.energy_mev_per_nucleon[0],
                    maximum_energy=si.energy_mev_per_nucleon[-1], table_name="HZE Si LET")
                if restricted.bin_edges is not None or not (
                        fixed_let_edges[0] <= min(si.let_total_mev_cm2_mg)
                        <= max(si.let_total_mev_cm2_mg) <= fixed_let_edges[-1]):
                    raise ValueError("This comparison requires a point source and covering LET grid.")
                edges = log_bin_edges_from_centers(restricted.x)
                implicit_count = fsum(v*(right-left) for v, left, right in zip(restricted.y, edges, edges[1:]))
                # Only the historical estimator discards bracketing points.
                # Both current paths must see the complete original point source.
                native = hze_energy_spectrum_to_let_spectrum(spectrum=s, table=si)
                fixed = hze_energy_spectrum_to_let_spectrum(spectrum=s, table=si, let_centers=fixed_let)
                raw, in_fixed = (sp.integral_conserved() for sp in (native, fixed))
                ordinary = stage.let_results_by_kind[kind].hze_let_by_z[z].integral_conserved()
                reference = _fixed_interval_integral(s.x, s.y, *bounds)
                if not all(isclose(v, reference, rel_tol=1e-12) for v in (raw, in_fixed, ordinary)):
                    raise ValueError("Point-source LET does not conserve the integral on the Si intersection.")
                rows.append({"nodes": len(grid), "ion": matched[z], "mode": mode.value,
                             "fixed_support_mev_per_nucleon": bounds, "legacy_implicit_energy_edges": (edges[0], edges[-1]),
                             "whole_energy": s.integral_conserved(),
                             "fixed_support_linear_energy": reference,
                             "legacy_implicit_energy_count": implicit_count, "fixed_let_axis_count": in_fixed,
                             "species_native_let_count": raw, "ordinary_common_let_count": ordinary})
    return {"schema": "radar.gcr-v4-zero-let-density-witness.v2", "source_version": VERSION,
            "orbit": "LEO", "Al_g_cm2": 0., "mission": asdict(config.mission),
            "status": "INCOMPLETE", "normative_export_allowed": False,
            "fixed_let_axis_mev_cm2_mg": fixed_let, "rows": rows}


def _zero_count_by_orbit(orbit: str, orbital: tuple[SpectrumProduct, ...], tables: ShieldingNormativeTables,
                        matched: dict[int, str]) -> Values:
    """Reference count on Si energy coverage; never presented as a reconstructed LET spectrum."""
    values: Values = {}
    for mode, kind in KINDS.items():
        sources = [p.spectrum for p in orbital if p.kind is kind and p.spectrum.species is not None
                   and p.spectrum.species.atomic_number != 1]
        subtotal = []
        seen: set[int] = set()
        for s in sources:
            assert s.species is not None and s.species.atomic_number is not None
            z = s.species.atomic_number
            if (z in seen or z not in matched or s.species.symbol != matched[z]
                    or s.assessment_mode is not mode or s.location is not SpectrumLocation.ON_ORBIT
                    or s.bin_edges is not None or s.x_unit is not Unit.MEV_PER_NUCLEON):
                raise ValueError("Unexpected zero-shield input for fixed Si-support witness.")
            seen.add(z)
            table = tables.hze_si_let_by_z[z].energy_mev_per_nucleon
            low, high = max(s.x[0], table[0]), min(s.x[-1], table[-1])
            count = _fixed_interval_integral(s.x, s.y, low, high)
            values[orbit, mode.value, 0., "fixed_Si_energy_support", matched[z]] = count
            subtotal.append(count)
        if seen != matched.keys():
            raise ValueError("Missing or repeated HZE component in zero-shield support witness.")
        values[orbit, mode.value, 0., "fixed_Si_energy_support", "matched_subset_sum"] = fsum(subtotal)
    return values


def calculate(*, fixed_zero_support: bool = False) -> dict[str, Any]:
    if OST_GCR_SOURCE_VERSION != VERSION or grid_sha256(BASE) != BASE_GRID_SHA256:
        raise ValueError("Replay requires the v4 source and the pinned 81-node base grid.")
    tables = load_normative_shielding_tables()
    matched, excluded = _roster(tables)
    configs = {s.name: build_stage4_reference_config(s, AssessmentMode.CUMULATIVE)
               for s in STAGE4_REFERENCE_SCENARIOS}
    config = next(iter(configs.values()))
    solar = build_calculation_solar_activity(config)
    if any(c.mission != config.mission or c.methodology != config.methodology for c in configs.values()):
        raise ValueError("Orbit cases cannot share a source with different missions or methods.")
    levels: list[Values] = []
    nesting = []
    previous_orbits: dict[str, tuple[SpectrumProduct, ...]] = {}
    previous_source: tuple[SpectrumProduct, ...] = ()
    for factor in FACTORS:
        grid = refine_grid(BASE, factor)
        model = OstGcrModel(energy_grid_mev_per_nucleon=grid, symbols=("H", *matched.values()),
                            solar_activity=solar, lag_boundary_grid=False)
        products = model.calculate(GcrModelInput(config.mission, solar)).products
        source = _selected(products)
        if previous_source:
            nesting.append({"location": "outside", "factor": factor,
                            **nesting_check(previous_source, source, orbital=False)})
        previous_source = source
        level: Values = {}
        for name, cfg in configs.items():
            on = _selected(apply_ost_geomagnetic_penetration_to_gcr_products(
                config=cfg, products=products).products)
            if name in previous_orbits:
                nesting.append({"location": name, "factor": factor,
                                **nesting_check(previous_orbits[name], on, orbital=True)})
            previous_orbits[name] = on
            level.update((_zero_count_by_orbit if fixed_zero_support else _level)(name, on, tables, matched))
        levels.append(level)
    rows, summary = _comparisons(levels)
    report = {
        "schema": "radar.gcr-v4-orbit-hze-density.v1", "source_version": VERSION,
        "status": "INCOMPLETE", "normative_export_allowed": False,
        "scope": "represented integrals, not pointwise agreement, all-ion output or physical qualification",
        "sources": "OST monthly source, no lag-guard augmentation; full finite-window OST orbit operator, Kp=3",
        "transport": "packaged primary HZE Al ranges and quarantined total Si LET; no nuclear loss/fragmentation",
        "proton": "CSDA used only for the shared LET axis; no proton observable or proton nuclear operator checked",
        "mass_policy": "rounded RADAR species label agrees with both tables; not a verified isotope assignment",
        "peaks": "peak of each source before orbital transmission; no extra mission time factor",
        "integral_units": {"peak": "cm^-2 s^-1", "cumulative": "cm^-2"},
        "mission": asdict(config.mission), "methodology": asdict(config.methodology),
        "orbits": {n: asdict(c.orbit) for n, c in configs.items()},
        "depths_g_cm2": DEPTHS, "grid_sha256": [grid_sha256(refine_grid(BASE, f)) for f in FACTORS],
        "fixed_source_endpoints_mev_per_nucleon": [BASE[0], BASE[-1]],
        "matched": list(matched.values()), "excluded": excluded,
        "nesting": nesting, "summary": summary, "rows": rows,
    }
    if fixed_zero_support:
        report.update({
            "schema": "radar.gcr-v4-zero-fixed-Si-energy-support.v1",
            "scope": "experimental conservation target at zero Al; not a LET spectrum or a test of its shape",
            "depths_g_cm2": (0.,), "proton": "no proton observable or transport",
            "transport": "zero Al exact identity; linear interpolation of energy spectrum exactly integrated over the intersection with tabulated Si energy coverage; no Si LET ordinates used",
            "energy_support_mev_per_nucleon": {symbol: [
                max(BASE[0], tables.hze_si_let_by_z[z].energy_mev_per_nucleon[0]),
                min(BASE[-1], tables.hze_si_let_by_z[z].energy_mev_per_nucleon[-1]),
            ] for z, symbol in matched.items()},
        })
    return report


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new JSON or JSON.gz with all rows")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--zero-let-probe", action="store_true", help="LEO zero-shield Fe/He localization, including 641 nodes")
    group.add_argument("--zero-support-matrix", action="store_true", help="Experimental fixed Si energy-support conservation target on all three orbits at zero Al")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("output already exists")
    report = zero_let_probe() if args.zero_let_probe else calculate(fixed_zero_support=args.zero_support_matrix)
    if args.output:
        write_new_json_report(args.output, report)
    print(json.dumps(report if args.zero_let_probe else {k: v for k, v in report.items() if k != "rows"},
                     indent=2, allow_nan=False))
