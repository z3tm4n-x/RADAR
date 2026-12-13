"""Paired OST proton transport checks: workbook -> CATIMA -> finer CATIMA."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radar.core.types import AssessmentMode, Particle  # noqa: E402
from radar.dose.proton_support import assess_proton_dose_support  # noqa: E402
from radar.erb.model import ErbModelInput  # noqa: E402
from radar.erb.shielding import calculate_erb_proton_shielding_spectrum  # noqa: E402
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum  # noqa: E402
from radar.pipelines.execution import build_pipeline_source_models  # noqa: E402
from radar.shielding.proton_al import load_proton_al_range_energy_table  # noqa: E402
from radar.shielding.proton_let_diagnostic import calculate_proton_let_diagnostic  # noqa: E402
from radar.shielding.proton_si_let import load_proton_si_let_table  # noqa: E402
from radar.shielding.resources import load_normative_shielding_tables  # noqa: E402
from radar.shielding.sep_proton import calculate_sep_proton_shielding_spectrum  # noqa: E402
from radar.solar_activity.model import build_calculation_solar_activity  # noqa: E402
from radar.validation.source_grid_matrix import _on_orbit, _selected, _source_products  # noqa: E402
from radar.validation.stage4_spectra import (  # noqa: E402
    STAGE4_REFERENCE_SCENARIOS, STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2,
    build_stage4_reference_config,
)

RUNNERS = {"sep": calculate_sep_proton_shielding_spectrum,
           "gcr": calculate_gcr_proton_shielding_spectrum,
           "erb": calculate_erb_proton_shielding_spectrum}
FILES = ("proton_al_range.csv", "proton_si_let.csv")


def pair(directory: Path, expected: tuple[str, str]) -> Any:
    al, si = paths = tuple(directory / name for name in FILES)
    if tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths) != expected:
        raise ValueError(f"Unmatched table pair in {directory}.")
    return replace(load_normative_shielding_tables(include_hze=False),
                   proton_al_range=load_proton_al_range_energy_table(al),
                   proton_si_let=load_proton_si_let_table(si))


def _trim(table: Any) -> Any:
    """Replay the pre-AP9-guard comparison on the original lower boundary."""
    i = table.energy_mev.index(0.1)
    return replace(table, **{f.name: getattr(table, f.name)[i:] for f in fields(table)})


def compare(orbit: int, old: Path, base: Path, fine: Path,
            primary_only: bool, trim: bool) -> list[dict[str, Any]]:
    tables = (
        pair(old, ("1fd8ccf7517e65dcc98535d361906d7910e56260b4f9016f157c70548e67fca6",
                   "e8b536e3a1eac9eefad062fd12d763f24d1a7f7cc84f311d510a323e2d0832d8")),
        pair(base, ("0783f1091b05c8a98465fbba591a912702ac69e1541cf0e5ab3570f99b36ac7c",
                    "7459f3f2e76e675d44e9c57fb6e284d8a65cb44583cbf50c3c8085461346dce7")),
        pair(fine, ("e83d216b9df12eecf7fb2e4be4d4939a1c7e84c99d3aefad532320d55294cd01",
                    "6390158ed24537e7a2fb166eaabfbcb5ad8f955af35a8a110222ee5d4f908ecd")),
    )
    if trim:
        tables = tuple(replace(t, proton_al_range=_trim(t.proton_al_range),
                               proton_si_let=_trim(t.proton_si_let)) for t in tables)
    scenario = STAGE4_REFERENCE_SCENARIOS[orbit]
    cfg = build_stage4_reference_config(scenario, AssessmentMode.PEAK)
    sources = _selected(_source_products(1))
    products, _ = _on_orbit(sources, cfg)
    erb = build_pipeline_source_models(cfg).erb_model
    trapped = erb.calculate(ErbModelInput(cfg, build_calculation_solar_activity(cfg)))
    protons = [p for p in (*products, *_selected(trapped.products))
               if p.spectrum.particle is Particle.PROTON]
    if sorted((p.spectrum.source.value, p.spectrum.assessment_mode.value) for p in protons) != sorted(
        (s, m) for s in RUNNERS for m in ("peak", "cumulative")
    ):
        raise ValueError("Unexpected orbital proton inventory.")
    records = []
    for p in protons:
        src, mode = p.spectrum.source.value, p.spectrum.assessment_mode.value
        for d in (0., *STAGE4_REFERENCE_SHIELD_THICKNESSES_G_CM2):
            row: dict[str, Any] = dict(orbit=scenario.name, source=src, mode=mode, al=d)
            previous = None
            for key, t in zip(("old", "catima", "fine"), tables, strict=True):
                result = RUNNERS[src](spectrum=p.spectrum, tables=t, thickness_g_cm2=d,
                                      include_secondary_protons=not primary_only)
                total = result.total
                if (total.y_unit != p.spectrum.y_unit or total.assessment_mode != mode
                        or (d == 0 and (total.x != p.spectrum.x or total.y != p.spectrum.y))):
                    raise ValueError("Mode/unit change or non-identity at zero Al.")
                item = row[key] = {k: getattr(result, k).integral_conserved() for k in (
                    "primary", "primary_survived", "secondary", "total")}
                if d:
                    edges = total.bin_edges
                    if previous is not None:
                        if total.x != previous.x or edges != previous.bin_edges:
                            raise ValueError("Mismatched output bins.")
                        item["l1_delta"] = fsum(
                            abs(a-b)*(hi-lo) for a, b, lo, hi in
                            zip(total.y, previous.y, edges[:-1], edges[1:], strict=True))
                    diag = calculate_proton_let_diagnostic(total, t.proton_si_let)
                    if diag.spectrum is None or not isclose(
                        diag.spectrum.integral_conserved() + diag.omitted_energy_integral,
                        item["total"], rel_tol=1e-11
                    ):
                        raise ValueError("Si LET ledger not closed.")
                    item["omitted"] = diag.omitted_energy_integral
                    if mode == "cumulative":
                        for name, window in (("si_rad", None), ("common_rad", (0.1, 1000.))):
                            item[name] = assess_proton_dose_support(
                                replace(p, spectrum=total), table=t.proton_si_let,
                                window_mev=window).covered_dose_rad
                previous = total
            records.append(row)
        print(scenario.name, src, mode, flush=True)
    return records


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("fine", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--primary-only", action="store_true")
    cli.add_argument("--lower-01", action="store_true", help="Replay without AP9 edge knots")
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = [pool.submit(compare, i, args.old, args.base, args.fine, args.primary_only, args.lower_01)
                   for i in range(3)]
        rows = [r for f in results for r in f.result()]
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"normative_export_allowed": False, "cases": rows, "primary_only": args.primary_only,
                   "lower_01": args.lower_01}, out, allow_nan=False)


if __name__ == "__main__":
    main()
