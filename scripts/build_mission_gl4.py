"""Offline GL4 response to basis vectors, independent of orbit, flux and time."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as GCR
from radar.core.constants import DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV as SEP
from radar.core.types import AssessmentMode
from radar.data.integrity import validate_normative_resource_integrity
from radar.erb.irene import AP9_MEV
from radar.erb.mcilwain import _PROTON_EDGES
from radar.gcr.event_grid import build_ost_event_grid_plan
from radar.report_io import write_new_json_report
from radar.shielding import proton_al_secondary as inner
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.solar_activity.model import build_calculation_solar_activity
from radar.validation.source_grid_matrix import refine_grid
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS,
    build_stage4_reference_config,
)
from scripts.check_secondary_mission45 import RESOURCES
from scripts.run_stage45_matrix import grids, layout
from scripts.stage4_secondary_batch_operator import Row, SHIELDS
from scripts.stage4_secondary_panel_batch import panel_weights
from scripts.stage45_native import LIB, Responses


def axes() -> dict[str, tuple[float, ...]]:
    cfg = build_stage4_reference_config(STAGE4_REFERENCE_SCENARIOS[0], AssessmentMode.PEAK)
    solar = build_calculation_solar_activity(cfg)
    sources = {"ap8": _PROTON_EDGES, "ap9": AP9_MEV}
    for factor in (2, 4):
        h = build_ost_event_grid_plan(
            base_grid=refine_grid(GCR, factor), symbols=("H",), solar_activity=solar
        )
        sources[f"gcr{factor}"] = h.ions[0].energy_grid_mev_per_nucleon
        sources[f"sep{factor}"] = refine_grid(SEP, factor)
    return sources


def basis(grid: tuple[float, ...], binned: bool) -> list[Row]:
    """Partition of unity: boxes for AP8 and linear nodal functions otherwise."""
    if binned:
        return [dict(x=(x, y), y=(1.0, 1.0)) for x, y in zip(grid, grid[1:])]
    result = []
    for i in range(len(grid)):
        left = max(0, i - 1)
        right = min(len(grid), i + 2)
        result.append(dict(x=grid[left:right], y=tuple(float(i == j) for j in range(left, right))))
    return result


def build(workers: int) -> Row:
    inputs = axes()
    domain = grids(
        [dict(source="ap8", edges_mev=_PROTON_EDGES), dict(source="ap9", edges_mev=None, x=AP9_MEV)]
    )
    edges = layout(domain, 1)
    groups = {key: basis(grid, key == "ap8") for key, grid in inputs.items()}
    curves = [r for group in groups.values() for r in group]
    k = load_normative_secondary_proton_kernel()
    s = load_normative_proton_al_range_table()
    end = bisect_right(
        edges, max(g[-1] for p in k.products for g in p.emitted_energy_mev_by_incident)
    )
    engine = Responses()
    jobs = []
    for d in SHIELDS[1:]:
        partition = inner._prepare_exit_depth_partition(
            output_edges_mev=edges,
            thickness_g_cm2=d,
            stopping_table=s,
            kernel=k,
            options=inner.DepthCrossingQuadrature(),
        )
        if not partition.budget_exceeded or partition.knots_g_cm2:
            raise ValueError("Unexpected shared depth policy.")
        weights, book = panel_weights(curves, d, s, k)
        es = sorted(weights)
        print(d, len(es), "entrance energies", flush=True)
        samples = engine.compute(es, d, edges[: end + 1], 1, workers)
        values = np.zeros((len(es), len(edges) - 1))
        values[:, :end] = samples[:, :-1]
        entries = [(i, j, w) for j, e in enumerate(es) for i, w in weights[e]]
        op = csr_matrix(
            ([w for i, j, w in entries], ([i for i, j, w in entries], [j for i, j, w in entries])),
            shape=(len(curves), len(es)),
        )
        counts = op @ values
        missing = op @ samples[:, -1]
        result = {}
        start = 0
        for key, group in groups.items():
            stop = start + len(group)
            out = domain[key[:3] if key.startswith(("sep", "gcr")) else key]
            indices = [edges.index(x) for x in out]
            native = np.column_stack(
                [counts[start:stop, i:j].sum(axis=1) for i, j in zip(indices, indices[1:])]
            )
            result[key] = dict(
                counts=native.tolist(),
                missing_mt3=(missing[start:stop] > 0).tolist(),
                below=counts[start:stop, : indices[0]].sum(axis=1).tolist(),
                cut150=counts[start:stop, edges.index(150.0) : indices[-1]].sum(axis=1).tolist(),
                outside=[
                    b["entire_panel_path_outside_reaction_support"]
                    + b["outside_panel_range_domain"]
                    for b in book[start:stop]
                ],
            )
            start = stop
        jobs.append(dict(depth=d, response=result))
    return dict(
        schema="radar.gl4.basis.v1",
        resources={k: validate_normative_resource_integrity(k).sha256 for k in RESOURCES},
        inputs=inputs,
        outputs=domain,
        threshold_mev=150.0,
        jobs=jobs,
        depth_steps=24,
        accelerator_sha256=sha256(LIB.read_bytes()).hexdigest(),
        normative_export_allowed=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new path.")
    write_new_json_report(args.output, build(args.workers))
    print(sha256(args.output.read_bytes()).hexdigest())
