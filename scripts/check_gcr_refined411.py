"""Recheck 4.11 flagged bands against the production GCR spectra before Al.

Run from the repository root with PYTHONPATH=src:
python -m scripts.check_gcr_refined411 PATH/TO/bands.csv NEW_OUTPUT_DIR
"""
import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np

from radar.core.display_units import seconds_for_mission_years
from radar.core.types import AssessmentMode, RadiationSource, SpectrumLocation, SpectrumQuantity
from radar.core.units import Unit
from radar.gcr.model import GcrModelInput
from radar.gcr.penetration import apply_ost_geomagnetic_penetration_to_gcr_products
from radar.pipelines.gcr import _apply_normative_source_domain_contract
from radar.shielding.mission_grids import mission_source_models
from radar.solar_activity.model import build_calculation_solar_activity
from radar.version import __version__
from scripts.check_gcr_cutoff411 import read_flags
from scripts.compare_spectra410 import store_csv
from scripts.run_comparison410 import SCENARIOS

REFERENCE_SHA256 = "25434af814d23ebfb845313340dd8cebbf973e7ede2f368279b9a912822dcb50"
LIMIT = 0.01


def reference_bands(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Expected the archived 4.11 bands.csv (gcr_411_18check).")
    groups = read_flags(path)
    rows = [r for bands in groups.values() for flags in bands.values() for r in flags]
    if len(groups) != 10 or len(rows) != 1503 or sum(r["mode"] == "peak" for r in rows) != 1002:
        raise ValueError("Incomplete 4.11 reference set.")
    if not all(0 < float(r["reference"]) < math.inf for r in rows):
        raise ValueError("Invalid reference area.")
    return groups


def production_curves(run):
    # The production monthly operator generates both modes in a single pass.
    # Do not supply the flagged energies, reference areas or panels to the model.
    cfg = SCENARIOS[run].config(AssessmentMode.PEAK)
    _, model, _ = mission_source_models(cfg, full_protons=True, level=2)
    if not model.lag_boundary_grid or model.cutoff_grid is None:
        raise ValueError(f"{run}: expected the refined production grid")
    raw = model.calculate(GcrModelInput(cfg.mission, build_calculation_solar_activity(cfg)))
    raw, _ = _apply_normative_source_domain_contract(raw, model_family=model.metadata.model_family)
    orbit = apply_ost_geomagnetic_penetration_to_gcr_products(config=cfg, products=raw.products)
    params = dict(orbit.penetration.parameters)
    years = cfg.mission.lifetime_years
    if (params.get("orbit_window_scope") != "full_mission_monthly"
            or params.get("source_bin_count") != str(12 * years)
            or not params.get("source_access_policy")):
        raise ValueError(f"{run}: expected full monthly GCR access")

    curves = {}
    for product in orbit.products:
        s = product.spectrum
        if s.quantity not in (SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
                              SpectrumQuantity.DIFFERENTIAL_FLUENCE):
            continue
        z = s.species.atomic_number
        if s.quantity is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX:
            mode, assessment, seconds = "peak", AssessmentMode.PEAK, None
            unit = Unit.DIFFERENTIAL_FLUX if z == 1 else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
        else:
            mode, assessment = "fluence", AssessmentMode.CUMULATIVE
            seconds = seconds_for_mission_years(years)
            unit = (Unit.DIFFERENTIAL_FLUENCE if z == 1
                    else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY)
        key = z, mode
        if (key in curves or s.source is not RadiationSource.GCR
                or s.location is not SpectrumLocation.ON_ORBIT
                or s.assessment_mode is not assessment or s.mission_duration_s != seconds
                or s.x_unit is not (Unit.MEV if z == 1 else Unit.MEV_PER_NUCLEON)
                or s.y_unit is not unit):
            raise ValueError(f"{run}: unexpected product {key}")
        x, y = np.asarray(s.x), np.asarray(s.y)
        if (x.ndim != 1 or len(x) < 2 or x.shape != y.shape or not np.isfinite(x).all()
                or not np.isfinite(y).all() or not (np.diff(x) > 0).all() or (y < 0).any()):
            raise ValueError(f"{run}: invalid spectrum {key}")
        curves[key] = s.species.symbol, x, y
    if set(curves) != {(z, m) for z in range(1, 93) for m in ("peak", "fluence")}:
        raise ValueError(f"{run}: missing GCR products")
    return curves


def band_area(x, y, lo, hi):
    """Clip the production piecewise-linear curve to exactly the archived interval."""
    if not x[0] <= lo < hi <= x[-1]:
        raise ValueError(f"Band [{lo}, {hi}] extends outside the production grid")
    i = int(x.searchsorted(lo, side="right"))
    j = int(x.searchsorted(hi, side="left"))
    # Old H bounds need not be current nodes. Only interpolate at those bounds;
    # keep every interior production node, including adjacent floating-point guards.
    left, right = np.interp([lo, hi], x, y)
    xx, yy = np.r_[lo, x[i:j], hi], np.r_[left, y[i:j], right]
    area = math.fsum(np.diff(xx) * (yy[1:] + yy[:-1]) * 0.5)
    if not math.isfinite(area):
        raise ValueError("Non-finite band area")
    return area, len(xx) - 1, bool(x[i - 1] == lo and x[j] == hi)


def compare(run, bands):
    curves = production_curves(run)
    rows = []
    for (z, lo, hi), flags in bands.items():
        for flag in flags:
            symbol, x, y = curves[z, flag["mode"]]
            if symbol != flag["symbol"]:
                raise ValueError(f"{run}: wrong species for Z={z}")
            area, panels, aligned = band_area(x, y, lo, hi)
            error = abs(area / float(flag["reference"]) - 1)
            rows.append({
                **{k: flag[k] for k in ("run", "mode", "z", "symbol", "lo", "hi", "reference",
                                        "reference_grid", "reference_change", "n1", "native_error")},
                "panels": panels, "aligned": aligned, "refined": area,
                "refined_error": error, "pass_1pct": error < LIMIT,
            })
    return rows


def summary(run, rows, seconds):
    return {
        "version": __version__, "run": run, "count": len(rows),
        "peak": sum(r["mode"] == "peak" for r in rows),
        "fluence": sum(r["mode"] == "fluence" for r in rows),
        "clipped": sum(not r["aligned"] for r in rows),
        "failed_1pct": sum(not r["pass_1pct"] for r in rows),
        "max_relative_error": max(r["refined_error"] for r in rows),
        "seconds": seconds, "reference_sha256": REFERENCE_SHA256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", action="append", help="Limit to one flagged case; repeatable")
    args = parser.parse_args()
    groups = reference_bands(args.reference)
    runs = args.run or list(groups)
    if len(set(runs)) != len(runs) or not set(runs) <= set(groups):
        parser.error(f"Choose distinct flagged runs from {list(groups)}")
    args.out.mkdir(parents=True, exist_ok=False)
    rows, totals = [], []
    start = time.perf_counter()
    for run in runs:
        t0 = time.perf_counter()
        result = compare(run, groups[run])
        rows.extend(result)
        totals.append(summary(run, result, time.perf_counter() - t0))
        print(totals[-1], flush=True)
    complete = len(runs) == len(groups)
    if complete and len(rows) != 1503:
        raise ValueError("Missing GCR band results")
    totals.append(summary("ALL" if complete else "SUBSET", rows, time.perf_counter() - start))
    store_csv(args.out / "bands.csv", rows)
    store_csv(args.out / "summary.csv", totals)
    print(totals[-1], flush=True)
    return int(bool(totals[-1]["failed_1pct"]))


if __name__ == "__main__":
    raise SystemExit(main())
