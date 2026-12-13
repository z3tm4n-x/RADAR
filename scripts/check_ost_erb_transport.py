"""OST E.1 time-step check before and after aluminium. No release qualification."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from radar.core.types import AssessmentMode, Particle, SpectrumCompleteness
from radar.erb.model import ErbModelInput, OstErbModel
from radar.erb.shielding import (
    calculate_erb_electron_shielding_spectrum,
    calculate_erb_proton_shielding_spectrum,
)
from radar.erb.trajectory import ErbTimeTrack, recommended_erb_steps
from radar.pipelines.execution import build_pipeline_source_models
from radar.shielding.resources import load_normative_shielding_tables, proton_table_identity
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.report_io import write_new_json_report
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2, build_stage4_reference_config,
)
from scripts.check_erb_sampling import KINDS, SCENARIOS, compare

DEPTHS = (0., *STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2)
Record = dict[str, Any]


def run(job: tuple[str, int, float]) -> Record:
    name, factor, longitude = job
    cfg = build_stage4_reference_config(SCENARIOS[name], AssessmentMode.CUMULATIVE)
    base = build_pipeline_source_models(cfg).erb_model
    if not isinstance(base, OstErbModel):
        raise ValueError("This test requires the OST model.")
    n = factor * recommended_erb_steps(cfg.orbit)
    model = replace(base, trajectory=ErbTimeTrack(longitude, n))
    result = model.calculate(ErbModelInput(cfg, build_calculation_solar_activity(cfg)))
    data = load_normative_shielding_tables(include_hze=False)
    spectra: Record = {}
    for product in result.products:
        if product.kind not in KINDS:
            continue
        s = product.spectrum
        params = dict(s.transformation_chain[0].parameters)
        counts = [int(params[f"track_{k}_intervals"]) for k in ("full", "partial", "missing")]
        covered = params["appendix_e_support"] == "covered"
        if sum(counts) != 10*n or min(counts) < 0 or covered != (counts[0] == 10*n):
            raise ValueError("Inconsistent E.1 support.")
        for d in DEPTHS:
            secondary = None
            if s.particle is Particle.PROTON:
                r = calculate_erb_proton_shielding_spectrum(
                    spectrum=s, tables=data, thickness_g_cm2=d)
                t = r.total
                secondary = r.secondary.integral_conserved()
                if not isclose(r.primary_survived.integral_conserved() + secondary,
                               t.integral_conserved(), rel_tol=1e-12):
                    raise ValueError("Proton balance failed.")
            else:
                t = calculate_erb_electron_shielding_spectrum(
                    spectrum=s, tables=data, thickness_g_cm2=d).primary
            if (t.y_unit != s.y_unit or t.assessment_mode != s.assessment_mode
                    or t.mission_duration_s != s.mission_duration_s
                    or t.completeness is not SpectrumCompleteness.INCOMPLETE
                    or (d == 0 and (t.y != s.y or t.x != s.x))):
                raise ValueError("Mode, status or zero-Al identity changed.")
            key = f"{s.particle.value}:{product.kind.value}:{d:g}"
            spectra[key] = dict(x=t.x, y=t.y, edges=t.bin_edges, unit=t.y_unit.value,
                                integral=t.integral_conserved(), secondary=secondary,
                                support_complete=covered, coverage=counts)
    if len(spectra) != 4*len(DEPTHS):
        raise ValueError("Missing or duplicate spectra.")
    print(name, factor, "done", flush=True)
    return dict(steps_per_turn=n, version=model.version, spectra=spectra,
                metadata=dict(result.method_metadata))


def paired(a: Record, b: Record) -> Record:
    if a["edges"] != b["edges"] or len(a["y"]) != len(b["y"]) or len(a["y"]) != len(a["x"]):
        raise ValueError("Spectral bins changed.")
    pair = compare(a, b)
    if a["integral"] == b["integral"] == 0:
        pair["below_one_percent"] = None
    return pair


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--longitude", required=True, type=float)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if not isfinite(args.longitude) or args.workers < 1 or args.output.exists():
        cli.error("Use a finite longitude, a positive worker count and a new output file.")
    jobs = [(s, f, args.longitude % 360) for f in (4, 2, 1) for s in SCENARIOS]
    cases: Record = {s: {} for s in SCENARIOS}
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        for (s, f, _), record in zip(jobs, pool.map(run, jobs), strict=True):
            cases[s][str(f)] = record
    comparisons = {}
    for name, levels in cases.items():
        for i, j in (("1", "2"), ("2", "4")):
            a, b = levels[i]["spectra"], levels[j]["spectra"]
            comparisons[f"{name}:{i}-{j}"] = {k: paired(a[k], b[k]) for k in a}
    write_new_json_report(args.output, dict(
        schema="radar.ost_erb.time_shield.v1", normative_export_allowed=False,
        proton_tables=proton_table_identity(), longitude=args.longitude % 360,
        policy="Time only. Full, partial, missing intervals. No verdict on gaps or joint zeros.",
        cases=cases, comparisons=comparisons,
    ))


if __name__ == "__main__":
    main()
