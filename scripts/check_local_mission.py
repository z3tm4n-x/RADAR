"""Step 4.8 R2: compare the local mission implementation with the pinned 4.6 run."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from typing import Any

from radar.erb.irene_replay import IreneBlockReplay, _APPROVED_SHA256
from radar.pipelines.execution import MissionRun, resolve_mission
from radar.project_io import calculate_project_file, read_project_file, save_project_file
from radar.report_io import write_new_json_report
from radar.shielding.mission_gl4 import MissionGL4
from radar.shielding.mission_local import LocalMissionGL4

BASELINE = "37ee08485cbd3b1d25eaa733feede3e6a26ea27bcb054ee6c2b1a39ca7e1deaa"
CASES = tuple("_".join(v) for v in product(("HEO", "LEO", "GEO"), ("8", "9"), ("peak", "cumulative")))
Row = dict[str, Any]


def local_for(path: Path) -> LocalMissionGL4:
    config = read_project_file(path).calculation_config
    run = resolve_mission(config, None)
    if run is None or not isinstance(run.gl4, LocalMissionGL4):
        raise ValueError(f"{path}: expected local GL4")
    return run.gl4


def run_case(folder: Path, blocks: Path, key: str, cache: MissionGL4) -> None:
    path = folder / f"{key}.json"
    gl = local_for(path)
    if (gl.fingerprint, gl.inputs, gl.outputs) != (cache.fingerprint, cache.inputs, cache.outputs):
        raise ValueError(f"{key}: incompatible response")
    gl.kernels.update(cache.kernels)
    replay = IreneBlockReplay(blocks, _APPROVED_SHA256) if "_9_" in key else None
    file = calculate_project_file(
        path, output_path=folder / f"{key}_out.json", mission=MissionRun(gl, replay),
    )
    if file.calculation_result is None or file.calculation_result.has_errors():
        raise ValueError(f"{key}: calculation failed")
    print(key, "saved", flush=True)


def recalculate(root: Path, folder: Path, workers: int) -> None:
    folder.mkdir(exist_ok=False)
    for key in CASES:
        src = read_project_file(root / "s46_full02" / f"{key}.json")
        cfg = replace(src.calculation_config, mission_grid_v3=True)
        save_project_file(folder / f"{key}.json", cfg)

    # No response files, model output or native engine handles cross the worker
    # boundary. Share only the four response matrices per depth in this test.
    gl = local_for(folder / f"{CASES[0]}.json")
    for d in gl.depths:
        gl._response("sep2", d)
        print("Al", d, flush=True)
    cache = MissionGL4(gl.fingerprint, gl.inputs, gl.outputs, gl.kernels)
    blocks = root / "s46_irene_blocks_v3.json"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(run_case, folder, blocks, k, cache) for k in CASES]
        for j in jobs:
            j.result()


def checked_pins(result: Row, expected: str) -> dict[str, str]:
    items = result["log"]["entries"][0]["details"]
    pins = {i["key"]: i["value"] for i in items}
    if len(pins) != len(items) or pins.pop("mission_gl4_sha256", None) != expected:
        raise ValueError("Missing or incorrect GL4 identity")
    return pins


def canonical_table(t: Row, reasons: dict[str, list[str]]) -> Row:
    """Compare reason multisets, not order. A reason may itself contain a semicolon."""
    meta = []
    for e in t["metadata"]:
        if e["key"] == "incomplete_reasons":
            values = json.loads(e["value"])
            if not isinstance(values, list) or not all(isinstance(s, str) for s in values):
                raise ValueError("Invalid incomplete reasons")
            reasons[t["table_id"]] = values
            e = dict(e, value=sorted(values))
        meta.append(e)
    return dict(t, metadata=meta)


def canonical_coverage(t: Row, reasons: dict[str, list[str]]) -> Row:
    rows = []
    for r in t["rows"]:
        values = reasons[r["table_id"]]
        if r["reason"] != "; ".join(dict.fromkeys(values)):
            raise ValueError(f"{r['table_id']}: coverage differs from spectrum reasons")
        rows.append(dict(r, reason=sorted(values)))
    return dict(t, rows=rows)


def compare(old: Row, new: Row, archived: str, local: str) -> dict[str, int]:
    if checked_pins(old, archived) != checked_pins(new, local):
        raise ValueError("Different mission inputs")
    if new["calculation_config"] != dict(old["calculation_config"], mission_grid_v3=True):
        raise ValueError("Different project settings")
    if new["has_errors"] is not False:
        raise ValueError("Calculation error")
    for field in ("component_statuses", "input_data_info"):
        if old[field] != new[field]:
            raise ValueError(f"Different {field}")

    # Expect a different source description only for the GL4 identifier.
    expected = [
        dict(m, source=m["source"].replace(f"GL4 sha256:{archived}", f"GL4 sha256:{local}"))
        for m in old["model_info"]
    ]
    if expected != new["model_info"]:
        raise ValueError("Different model, version, status or source")

    previous = {t["table_id"]: t for t in old["output_tables"]}
    current = {t["table_id"]: t for t in new["output_tables"]}
    if (len(previous) != len(old["output_tables"]) or len(current) != len(new["output_tables"])
            or previous.keys() != current.keys()):
        raise ValueError("Different or duplicate output tables")
    coverage = previous["required_spectral_coverage"]["rows"]
    required = {r["table_id"] for r in coverage}
    if len(required) != 55 or len(coverage) != 55 or not required <= current.keys():
        raise ValueError("Missing required table")
    counts = dict(orbit=0, protected=0, required=0, orbit_points=0, protected_points=0,
                  required_points=0, required_zeros=0)
    before: dict[str, list[str]] = {}
    after: dict[str, list[str]] = {}
    for key, t in previous.items():
        if key == "required_spectral_coverage":
            continue
        if canonical_table(t, before) != canonical_table(current[key], after):
            diffs = [k for k in t if t[k] != current[key].get(k)]
            raise ValueError(f"{key}: different {diffs}")
        location = {e["key"]: e["value"] for e in t["metadata"]}.get("location")
        if location not in ("on_orbit", "behind_shield"):
            continue
        group = "orbit" if location == "on_orbit" else "protected"
        counts[group] += 1
        counts[group + "_points"] += len(t["rows"])
        if key in required:
            counts["required"] += 1
            counts["required_points"] += len(t["rows"])
            counts["required_zeros"] += sum(r["value"] == 0 for r in t["rows"])
    cover = "required_spectral_coverage"
    if canonical_coverage(previous[cover], before) != canonical_coverage(current[cover], after):
        raise ValueError("Different spectral coverage")
    counts["reordered_reasons"] = sum(before[k] != after[k] for k in before)
    if (counts["orbit"], counts["protected"], counts["required"]) != (119, 1135, 55):
        raise ValueError("Incomplete spectral matrix")
    return counts


def audit(root: Path, folder: Path, report: Row) -> Row:
    digests = {f"{p['orbit']}_{p['model']}_{p['mode']}": p["project_sha256"]
               for p in report["projects"]}
    local = local_for(folder / f"{CASES[0]}.json").fingerprint
    rows = []
    for key in CASES:
        filename = f"{key}_out.json"
        old = (root / "s46_full02" / filename).read_bytes()
        if sha256(old).hexdigest() != digests[key]:
            raise ValueError(f"{key}: wrong reference project")
        new = (folder / filename).read_bytes()
        stats = compare(json.loads(old)["calculation_result"], json.loads(new)["calculation_result"],
                        report["gl4"], local)
        print(key, stats, flush=True)
        rows.append(dict(case=key, sha256=sha256(new).hexdigest(), **stats))
    return dict(reference=BASELINE, local=local, projects=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("outputs/validation"))
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    cli.add_argument("--audit-only", action="store_true", help="compare existing results")
    args = cli.parse_args()
    raw = (args.folder / "s46_complete02.json").read_bytes()
    if sha256(raw).hexdigest() != BASELINE:
        raise ValueError("Wrong 4.6 reference report")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.audit_only:
        recalculate(args.folder, args.matrix, args.workers)
    write_new_json_report(args.output, audit(args.folder, args.matrix, json.loads(raw)))
