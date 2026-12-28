"""4.8: bisect the depth panels on the actual M2 proton input spectra."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from radar.report_io import write_new_json_report
from radar.shielding.mission_gl4 import MissionGL4
from radar.shielding.mission_local import _build_depth
from radar.shielding.mission_native import LIB, Responses
from scripts.check_stage48 import DEPTHS, require

BASIS = "f2b3e0cafacd243bf5e18fd51d7f1aaefa8795162f444e2ce17f1c9a51e92d28"


class Bisected(Responses):
    """Use the same engine and GL4 nodes; bisect only the depth panels."""

    def compute(self, energies, d, edges, halves, workers):
        require(halves == 1, "unexpected nominal depth")
        return super().compute(energies, d, edges, 2, workers)


def meta(t):
    return {entry["key"]: entry["value"] for entry in t["metadata"]}


def measure(old, new, edges):
    require(np.all(np.isfinite([old, new])) and min(old.min(), new.min()) >= 0, "invalid count")
    a, b = float(old.sum()), float(new.sum())
    bad = np.flatnonzero((old != new) & (abs(old - new) >= 0.01 * new))
    return dict(
        integrals=[a, b],
        nonzero=int(np.count_nonzero((old != 0) | (new != 0))),
        deviations=[
            dict(
                lower=float(edges[i]),
                upper=float(edges[i + 1]),
                original=float(old[i]),
                refined=float(new[i]),
                change=float(abs(new[i] - old[i])),
                fraction=float(abs(new[i] - old[i]) / b) if b else None,
            )
            for i in bad
        ],
    )


def check_project(tables, model, base, fine):
    tabs = {t["table_id"]: t for t in tables}
    src = {
        m["source"]: t
        for t in tables
        if (m := meta(t)).get("particle") == "proton" and m.get("location") == "on_orbit"
    }
    idx = {
        (r["thickness_g_cm2"], int(r["item"])): tabs[r["table_id"]]
        for r in tabs["required_spectral_coverage"]["rows"]
    }
    require(len(idx) == 55 and len(src) == 3, "missing project output")
    rows = []
    for d in DEPTHS[1:]:
        common = np.array(json.loads(meta(idx[d, 9])["bin_edges"]))
        sums = []
        for n, i in [("sep", 6), ("gcr", 7), ("erb", 8)]:
            s = src[n]
            key = n + "2" if i != 8 else "ap" + model
            axis = (
                tuple(json.loads(meta(s)["bin_edges"]))
                if meta(s).get("bin_edges")
                else tuple(r["x"] for r in s["rows"])
            )
            require(axis == base.inputs[key], key)
            y = np.array([r["value"] for r in s["rows"]])
            op, ref = base.kernels[key, d], fine[key, d]
            old, new = (np.einsum("i,ij->j", y, m.counts) for m in (op, ref))
            cuts = [float(y @ m.cut150) for m in (op, ref)]
            require(all(0 <= c <= x.sum() * (1 + 1e-12) for c, x in zip(cuts, (old, new))), key)
            t = idx[d, i]
            edges = np.array(json.loads(meta(t)["bin_edges"]))
            require(tuple(edges) == base.outputs[key[:3]], key)
            total = np.array([r["value"] for r in t["rows"]]) * np.diff(edges)
            updated = total + (new - old)
            j = edges.searchsorted(0.5 * (common[:-1] + common[1:])) - 1
            require(min(j) >= 0 and max(j) < len(total), "common support")
            sums.append(np.stack((total, updated))[:, j] * np.diff(common) / np.diff(edges)[j])
            rows.append(
                dict(
                    depth=d,
                    source=key,
                    secondary=measure(old, new, edges),
                    cut150=cuts,
                    total=measure(total, updated, edges),
                )
            )
        original, revised = np.sum(sums, axis=0)
        check = np.array([r["value"] for r in idx[d, 9]["rows"]]) * np.diff(common)
        require(np.allclose(check, original, rtol=1e-10, atol=0), ("sum", model, d))
        rows.append(dict(depth=d, source="sum", total=measure(original, revised, common)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    base = MissionGL4.load(args.folder / "s48_m1_basis.json.gz", BASIS)
    engine = Bisected()
    fine, pins, results = {}, {}, {}
    for d in DEPTHS[1:]:
        print("Al", d, flush=True)
        fine.update(_build_depth(base.inputs, base.outputs, d, engine))
    for k in product(("LEO", "GEO", "HEO"), ("8", "9"), ("peak", "cumulative")):
        name = "_".join(k)
        print(name, flush=True)
        raw = (args.folder / "s48_m2_monthly_projects_v2" / (name + "_out.json")).read_bytes()
        pins[name] = sha256(raw).hexdigest()
        tables = json.loads(raw)["calculation_result"]["output_tables"]
        results[name] = check_project(tables, k[1], base, fine)
    write_new_json_report(
        args.report,
        dict(
            projects=results,
            projects_sha256=pins,
            basis_sha256=BASIS,
            native_sha256=sha256(LIB.read_bytes()).hexdigest(),
            status="INCOMPLETE",
            normative_export_allowed=False,
        ),
    )


if __name__ == "__main__":
    main()
