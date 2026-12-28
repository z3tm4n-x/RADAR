"""Stage 4.8: isolate orbit and local-time sampling on the M2 mission spectra."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from radar.geomagnetic.ost_mission import monthly_access
from radar.report_io import write_new_json_report
from scripts import check_zh_m2 as m2
from scripts.check_stage48 import M2, require


def above(x, y, cut):
    lo = max(cut, x[0])
    nodes = np.r_[lo, x[x > lo]]
    return float(trapezoid(np.interp(nodes, x, y), nodes))


def compare(x, a, b, proton):
    ref = above(x, b, 0)
    widths = 0.5 * (np.r_[x[1:], x[-1]] - np.r_[x[0], x[:-1]])
    impacts = abs(a - b) * widths
    bad = (a != b) & (abs(a - b) >= 0.01 * b)
    return dict(
        channels=int(np.count_nonzero((a != 0) | (b != 0))),
        flagged=int(bad.sum()),
        single_zero=int(np.count_nonzero((a == 0) != (b == 0))),
        deviations=[
            dict(
                energy=float(x[i]),
                original=float(a[i]),
                refined=float(b[i]),
                absolute_difference=float(abs(a[i] - b[i])),
                weighted_change=float(impacts[i]),
                fraction=float(impacts[i] / ref) if ref else None,
            )
            for i in np.flatnonzero(bad)
        ],
        integrals={
            str(cut): [above(x, a, cut), above(x, b, cut)]
            for cut in ((0, 1, 10, 100) if proton else (0,))
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    blob = args.archive.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == M2, "M2 archive SHA-256")
    saved = {
        sc["scenario"]: {
            p["key"]: p["product"]["spectrum"] for p in sc["levels"][1]["on_orbit_sources"]
        }
        for sc in json.loads(gzip.decompress(blob))["scenarios"]
    }
    products = m2.matrix._selected(m2.matrix._source_products(2, gcr_lag_boundary_grid=True))
    m2.matrix._assert_roster(products)
    grid = m2._rigidity_grid(products, include_diagnostic_nodes=False)
    index = {x: j for j, x in enumerate(grid.values_gv)}
    base = m2.build_stage4_reference_config(
        m2.STAGE4_REFERENCE_SCENARIOS[0], m2.AssessmentMode.PEAK
    )
    solar = m2.build_calculation_solar_activity(base)
    source = m2.OstGcrModel(
        energy_grid_mev_per_nucleon=m2.matrix.refine_grid(m2.BASE, 2), lag_boundary_grid=True
    )
    plan = source._prepare_event_grid(solar)
    months = [source._source_spectra_for_month(solar, m, plan) for m in range(m2.MONTHS)]
    rows = []
    for case in m2.STAGE4_REFERENCE_SCENARIOS:
        for steps, hours in ((120, 24), (240, 24), (120, 48)):
            print(case.name, steps, hours, flush=True)
            access = monthly_access(
                case.orbit,
                grid,
                duration_s=m2.MONTH * m2.MONTHS,
                months=m2.MONTHS,
                steps_per_orbit=steps,
                mlt_sample_count=hours,
                kp=3,
            )
            mean = tuple(access.mean(axis=0).tolist())
            for p in products:
                key = m2.matrix._key(p)
                s = p.spectrum
                acc = m2.SourceAccess.prepare(p, index)
                if key.startswith("gcr:"):
                    ions = [v.ion(s.species.symbol) for v in months]
                    main = np.array([ion.main.y for ion in ions]) + np.array(
                        [ion.nek.y for ion in ions]
                    )
                    akl = np.array([ion.akl.y for ion in ions])
                    b = m2.statistics(
                        main,
                        akl,
                        access[:, list(acc.indices)],
                        access[:, list(acc.akl_indices or acc.indices)],
                    )[0 if s.assessment_mode is m2.AssessmentMode.PEAK else 1]
                else:
                    b = np.array(acc.apply(mean))
                ref = saved[case.name][key]
                require(s.x == tuple(ref["x"]), key)
                a = np.array(ref["y"])
                if (steps, hours) == (120, 24):
                    require(np.allclose(a, b, atol=0, rtol=1e-9), (key, case.name, max(abs(a - b))))
                else:
                    rows.append(
                        dict(
                            orbit=case.name,
                            steps=steps,
                            hours=hours,
                            source=key,
                            **compare(np.array(s.x), a, b, key.endswith(":1")),
                        )
                    )
    require(len(rows) == 1404, "incomplete R3 inventory")
    for r in rows:
        for cut, (a, b) in r["integrals"].items():
            require(
                (a == b == 0) or (a > 0 and b > 0 and abs(a - b) < 0.01 * b),
                (r["orbit"], r["source"], cut, a, b),
            )
    write_new_json_report(
        args.report,
        dict(rows=rows, input_sha256=M2, status="INCOMPLETE", normative_export_allowed=False),
    )


if __name__ == "__main__":
    main()
