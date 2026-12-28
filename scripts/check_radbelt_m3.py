"""M3: compare fresh AE8/AP8 spectra and map flags with the pinned Step 4.3 grids."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from radar.erb import mcilwain as lm
from radar.report_io import write_new_json_report
from scripts import check_erb_sampling as sampling
from scripts.stage45_erb_inputs import AP8_INDEX, ORBITS, PROFILE, _read


def audit(folder, name, grid):
    cfg = sampling.build_stage4_reference_config(
        sampling.SCENARIOS[name], sampling.AssessmentMode.PEAK, profile=PROFILE,
    )
    cfg = replace(cfg, mission_grid_v3=grid == "double")
    index = _read(folder / "ae8_al_audit_1226_v2.json", AP8_INDEX)
    key = dict(k.split(":") for k in index["cases"])[name]
    base = _read(folder / f"ae8_audit_1226_v2_{name}.json", key)["cases"][name]["runs"][grid]
    model = sampling.build_pipeline_source_models(cfg).erb_model
    result = model.calculate(lm.ErbModelInput(cfg, sampling.build_calculation_solar_activity(cfg)))
    meta = dict(result.method_metadata)
    sha = meta.pop("radbelt_irbem_sha256")
    if len(bytes.fromhex(sha)) != 32 or meta != base["metadata"]:
        raise ValueError(f"{name}: library or orbit metadata mismatch.")
    checks = {}
    for product in result.products:
        if product.kind not in sampling.KINDS:
            continue
        s = product.spectrum
        key = s.particle.value + " " + product.kind.value
        ref = base["spectra"][key]
        params = dict(s.transformation_chain[0].parameters)
        if (params.pop("radbelt_irbem_sha256") != sha or params != ref["sampling"]
                or list(s.y) != ref["y"] or list(s.x) != ref["x"] or list(s.bin_edges) != ref["edges"]
                or s.y_unit.value != ref["unit"] or list(s.incomplete_reasons) != ref["incomplete_reasons"]):
            raise ValueError(f"{name}: unexpected output changes in {key}.")
        checks[key] = dict(channels=len(s.y), support=params["radbelt_trace_support"],
                           joint=params.get("radbelt_joint_time_fraction"),
                           paths=params["radbelt_map_support"],
                           inversions=sum(int(v) for k, v in params.items() if k.endswith("_rising_pairs")))
    if set(checks) != set(base["spectra"]):
        raise ValueError(f"{name}: incomplete spectrum comparison.")
    return dict(sha256=sha, solar_fraction_max=meta["solar_fraction_max"], comparisons=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=Path("outputs"), type=Path)
    parser.add_argument("--grid", choices=("base", "double"), default="double")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {o: pool.submit(audit, args.folder, o, args.grid) for o in sorted(ORBITS)}
        results = {o: job.result() for o, job in jobs.items()}
    write_new_json_report(args.output, results)


if __name__ == "__main__":
    main()
