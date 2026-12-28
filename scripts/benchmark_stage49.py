"""4.9: one project per fresh process; time the file API, then verify every spectrum."""

# ruff: noqa: E402 -- include imports in startup time
from __future__ import annotations

from time import perf_counter

_START = perf_counter()

import argparse
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from radar import project_io
from radar.erb import irbem, irene, mcilwain
from radar.erb.irene_replay import IreneBlockReplay, _APPROVED_SHA256
from radar.erb.workers import erb_workers
from radar.gcr.model import OstGcrModel
from radar.geomagnetic import ost_penetration
from radar.local_cache import local_cache
from radar.pipelines.execution import MissionPipelines, MissionRun, resolve_mission
from radar.report_io import write_new_json_report
from radar.sep.model import OstSepModel
from radar.shielding import mission_local
from radar.shielding.hze_policy import CatimaHzeTransportOptions


def compare(reference, actual):
    """Only the project envelope (creation time, etc.) is outside the comparison."""
    old, new = (json.loads(p.read_bytes())["calculation_result"] for p in (reference, actual))
    if old != new:
        changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        raise ValueError(f"Calculation changed: {changed}")
    tables = old["output_tables"]
    spectra = [t for t in tables if t["kind"] == "spectrum"]
    if not spectra or len({t["table_id"] for t in tables}) != len(tables):
        raise ValueError("Missing spectra or duplicate table")
    return dict(
        tables=len(tables),
        spectra=len(spectra),
        channels=sum(len(t["rows"]) for t in spectra),
        identical_result=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), help="ERB process limit")
    parser.add_argument(
        "--blocks", type=Path, help="Approved historical IRENE replay, not cold start"
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.report.exists()
        or args.report.resolve() == args.output.resolve()
    ):
        raise ValueError("Use new separate paths")
    measurements = {}
    rows = {"reused": 0, "computed": 0}
    compute = mission_local.PreparedRows.compute

    @wraps(compute)
    def count_rows(store, *a, **kw):
        used, fresh = store.reused, store.computed
        result = compute(store, *a, **kw)
        rows["reused"] += store.reused - used
        rows["computed"] += store.computed - fresh
        return result

    def time_call(owner, name, key):
        original = getattr(owner, name)

        @wraps(original)
        def timed(*a, **kw):
            t = perf_counter()
            value = original(*a, **kw)
            measurements[key] = measurements.get(key, 0.0) + (perf_counter() - t)
            return value

        stack.enter_context(patch.object(owner, name, timed))

    with ExitStack() as stack:
        stack.enter_context(local_cache(args.cache_dir))
        time_call(project_io, "save_project_file", "save")
        time_call(project_io, "execute_calculation", "execute")
        for stage in ("sep", "gcr", "erb"):
            time_call(MissionPipelines, stage, stage)
        # A joint run may prepare both sources during the first pipeline.
        # These are nested timings, not extra stages to add to the total.
        time_call(OstSepModel, "calculate", "external_sep_ost")
        time_call(OstGcrModel, "calculate", "external_gcr_ost")
        time_call(OstGcrModel, "_prepare_event_grid", "external_gcr_grid")
        time_call(ost_penetration, "joint_access", "joint_access")
        time_call(ost_penetration, "mission_access", "fixed_access")
        time_call(ost_penetration, "monthly_access", "monthly_access")
        time_call(mission_local, "_build_depth", "gl4_build")
        stack.enter_context(patch.object(mission_local.PreparedRows, "compute", count_rows))
        time_call(mission_local.Responses, "compute", "gl4_native")
        time_call(mission_local, "_decode_depth", "gl4_read")
        time_call(CatimaHzeTransportOptions, "calculate", "catima_hze")
        time_call(mcilwain.McIlwainAe8Ap8ErbModel, "calculate", "ae8")
        time_call(irbem, "_historical_fields", "irbem")
        time_call(mcilwain, "_integral_rows", "map_lookup")
        time_call(irene.IreneMissionErbModel, "calculate", "irene")
        calls = []
        native = irene.run_irene

        @wraps(native)
        def timed_pair(positions, *a, **kw):
            start = perf_counter()
            pair = native(positions, *a, **kw)
            calls.append(dict(start=start - _START, seconds=perf_counter() - start, rows=len(positions)))
            return pair

        stack.enter_context(patch.object(irene, "run_irene", timed_pair))
        measurements["startup"] = perf_counter() - _START
        mission = None
        if args.blocks:
            config = project_io.read_project_file(args.project).calculation_config
            run = resolve_mission(config, None)
            if not run or not config.irene_full_mission:
                raise ValueError("Block replay needs a full mission project")
            mission = MissionRun(run.gl4, IreneBlockReplay(args.blocks, _APPROVED_SHA256))
        with erb_workers(args.workers) as workers:
            result = project_io.calculate_project_file(
                args.project, output_path=args.output, mission=mission
            )
        measurements["total"] = perf_counter() - _START
        if result.calculation_result is None or result.calculation_result.has_errors():
            raise ValueError("Failed calculation")
    print(args.project.stem, measurements, flush=True)
    check = compare(args.reference, args.output) if args.reference else None
    write_new_json_report(
        args.report,
        dict(
            seconds=measurements,
            gl4_rows=rows,
            check=check,
            cache=args.cache_dir is not None,
            erb_worker_limit=workers,
            irene_pairs=sorted(calls, key=lambda item: item["start"]),
            input_sha256=sha256(args.project.read_bytes()).hexdigest(),
            reference_sha256=sha256(args.reference.read_bytes()).hexdigest()
            if args.reference
            else None,
            pinned_midpoints=bool(args.blocks),
            normative_export_allowed=False,
        ),
    )


if __name__ == "__main__":
    main()
