"""Reproduce the 0.2.1 spectra used for K/L and COSRAD comparisons.

The ten-year runs exceed stock GCR search budgets. --diagnostic-limits
raises only the two global search guards, in this process only. It never
changes the grid, search tolerance, mission timeline or physical models.
--grid-only reports the work needed without performing particle transport.
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from radar.calculation import execute_calculation
from radar.core.profiles import MethodologyProfile
from radar.core.project import (
    CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig, ShieldingConfig,
)
from radar.core.types import AssessmentMode, DoseQuantity, OrbitType
from radar.core.units import Unit
from radar.erb.workers import erb_workers
from radar.gcr import event_grid
from radar.local_cache import local_cache
from radar.pipelines.execution import build_pipeline_source_models
from radar.report_io import write_new_json_report
from radar.solar_activity.model import build_calculation_solar_activity
from radar.spectral_coverage import COVERAGE_TABLE_ID
from radar.version import __version__

DEPTHS = (0.01, 0.0316, 0.1, 0.3, 0.316, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0, 31.6, 100.0)
DIAGNOSTIC_LIMITS = {
    "MAX_EVENT_GRID_COORDINATE_EVALUATIONS": 2_000_000,
    "MAX_EVENT_GRID_CANDIDATES": 32_768,
}


@dataclass(frozen=True)
class Scenario:
    perigee: int
    apogee: int
    inclination: float
    year: int = 2026
    years: int = 10
    q: float = 0.1

    def config(self, mode):
        circular = self.perigee == self.apogee
        peak = mode == AssessmentMode.PEAK
        return CalculationConfig(
            mission=MissionConfig(self.year, self.years, sep_exceedance_probability=self.q),
            orbit=OrbitConfig(
                OrbitType.CIRCULAR if circular else OrbitType.ELLIPTIC,
                self.perigee, self.apogee, self.inclination, 0,
            ),
            shielding=ShieldingConfig(DEPTHS),
            methodology=MethodologyConfig(profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN),
            kp=3,
            mission_grid_v3=True,
            assessment_mode=AssessmentMode(mode),
            dose_quantity=DoseQuantity.DOSE_RATE if peak else DoseQuantity.ACCUMULATED_DOSE,
            dose_unit=Unit.RAD_PER_SECOND if peak else Unit.RAD,
        )


SCENARIOS = {
    "K46_01_GEO_P010": Scenario(36000, 36000, 0),
    "K46_02_HEO_P010": Scenario(600, 40000, 63),
    "K46_03_HEO_P001": Scenario(600, 40000, 63, q=0.01),
    "K46_04_HEO_P001_Y1": Scenario(600, 40000, 63, year=2020, q=0.01),
    "K46_05_HEO_P010_Y1": Scenario(600, 40000, 63, year=2020),
    "LEO400_516": Scenario(400, 400, 51.6),
    "LEO400_98": Scenario(400, 400, 98),
    **{f"LEO{h}_60": Scenario(h, h, 60) for h in (400, 800, 1500, 3000, 7000)},
    "EQ1600": Scenario(1600, 1600, 0, 2009, 1),
    "EQ35786": Scenario(35786, 35786, 0, 2009, 1),
}


def limits_context(diagnostic):
    return patch.multiple(event_grid, **DIAGNOSTIC_LIMITS) if diagnostic else nullcontext()


def grid_counts(case, diagnostic):
    """Same GCR plan for all inclinations, modes and SEP probabilities at given dates."""
    config = case.config("cumulative")
    solar = build_calculation_solar_activity(config)
    with limits_context(diagnostic):
        model = build_pipeline_source_models(config).gcr_model
        plan = model._prepare_event_grid(solar)
    return dict(
        coordinate_evaluations=plan.coordinate_evaluations,
        annual_crossing_candidates=plan.annual_crossing_candidates,
        source_point_evaluations=plan.source_point_evaluations,
        max_nodes=max(len(i.energy_grid_mev_per_nucleon) for i in plan.ions),
    )


def validate(records, mode):
    """Reject missing channels, rate/fluence mixups and inconsistent averaging intervals."""
    expected_mode = "peak" if mode == AssessmentMode.PEAK else "fluence"
    expected = {(source, "proton", None, None) for source in ("sep", "gcr", "erb")}
    expected.add(("erb", "electron", None, None))
    expected.update(("gcr", "ion", z, None) for z in range(2, 93))
    expected.update(("sep", "ion", z, None) for z in (2, *range(6, 29)))
    for d in DEPTHS:
        expected.add(("erb", "electron", None, d))
        expected.update((s, "hze_let", None, d) for s in ("sep", "gcr"))
        for s in ("sep", "gcr", "erb"):
            expected.update((s, k, None, d) for k in ("proton", "proton_let"))
    seen = {(s["source"], s["kind"], s["z"], s["depth"]) for s in records}
    if seen != expected or len(records) != len(expected):
        raise ValueError(f"Unexpected spectrum roster: {seen ^ expected}")
    for s in records:
        kind = s["kind"]
        if kind == "ion":
            units = (Unit.MEV_PER_NUCLEON, Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY,
                     Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY)
        elif kind.endswith("_let"):
            units = (Unit.LET, Unit.DIFFERENTIAL_LET_FLUX, Unit.DIFFERENTIAL_LET_FLUENCE)
        else:
            units = (Unit.MEV, Unit.DIFFERENTIAL_FLUX, Unit.DIFFERENTIAL_FLUENCE)
        if (s["mode"], s["x_unit"], s["y_unit"]) != (
            expected_mode, units[0], units[1 if expected_mode == "peak" else 2]
        ):
            raise ValueError(f"Unexpected mode or units: {s['table']}")
        x, y, edges = s["x"], s["y"], s["edges"]
        if not (len(x) == len(y) >= 2 and all(isfinite(a) and a >= 0 for a in x + y)
                and all(a < b for a, b in zip(x, x[1:]))):
            raise ValueError(f"Invalid spectrum: {s['table']}")
        binned = s["depth"] is not None or s["source"] == "erb"
        if binned != (edges is not None) or (edges is not None and not (
            len(edges) == len(x) + 1 and all(isfinite(a) for a in edges)
            and all(a < mid < b for a, mid, b in zip(edges, x, edges[1:]))
        )):
            raise ValueError(f"Invalid energy/LET channels: {s['table']}")


def extract(run, result):
    tables = {t.table_id: t for t in result.output_tables}
    mode = result.config.assessment_mode
    records = []

    def add(t, kind, depth, status):
        meta = dict(t.metadata)
        records.append(dict(
            run=run, mode="peak" if mode == AssessmentMode.PEAK else "fluence",
            kind=kind, source=meta["source"], depth=depth, status=status,
            z=int(meta["species_z"]) if kind == "ion" else None,
            x=[r.cells[0] for r in t.rows], y=[r.cells[1] for r in t.rows],
            edges=json.loads(meta.get("bin_edges", "null")), table=t.table_id,
            x_unit=t.columns[0].unit, y_unit=t.columns[1].unit,
            **{k: v for k, v in meta.items() if k.startswith("radbelt_")},
        ))

    for t in tables.values():
        meta = dict(t.metadata)
        if meta.get("location") == "on_orbit" and meta.get("assessment_mode") == mode:
            p = meta["particle"]
            add(t, "ion" if p == "hze" else p, None, meta.get("completeness"))
    for r in tables[COVERAGE_TABLE_ID].rows:
        item, product, source, depth, _, _, status, table_id = r.cells[:8]
        if item not in (9, 16):
            add(tables[table_id], product.removeprefix(source + "_").removesuffix("_energy"),
                depth, status)
    validate(records, mode)
    return records


def run_case(run, folder, diagnostic=False):
    path = folder / f"radar_{run}.json"
    if path.exists():
        raise FileExistsError(path)
    case = SCENARIOS[run]
    series = []
    limits = DIAGNOSTIC_LIMITS if diagnostic else {}
    for mode in ("cumulative", "peak"):
        start = monotonic()
        print(run, mode, "starting", flush=True)
        with limits_context(diagnostic):
            series.extend(extract(run, execute_calculation(case.config(mode))))
        print(run, mode, "done", len(series), round(monotonic() - start, 2), flush=True)
    write_new_json_report(path, dict(version=__version__, scenario=asdict(case),
                                     diagnostic_limits=limits, series=series))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=SCENARIOS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--diagnostic-limits", action="store_true")
    parser.add_argument("--grid-only", action="store_true")
    args = parser.parse_args()
    with local_cache(args.cache_dir), erb_workers(args.workers):
        for key in args.cases:
            if args.grid_only:
                print(key, grid_counts(SCENARIOS[key], args.diagnostic_limits))
            else:
                run_case(key, args.out, args.diagnostic_limits)
