"""Replay item 9 from the pinned 4.10 shielded inputs; no new IRENE calls."""

import argparse
from dataclasses import replace
from functools import lru_cache
import json
from math import fsum
from pathlib import Path

from radar.aggregate_outputs import aggregate_output_table
from radar.core.products import SpectrumProduct
from radar.core.spectra import ParticleSpecies, ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AngularBasis,
    AssessmentMode,
    Particle,
    RadiationProductKind as Kind,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
    TemporalBasis,
)
from radar.core.units import Unit
from radar.erb.mcilwain import McIlwainAe8Ap8ErbModel
from radar.erb.shielding import calculate_erb_proton_shielding_spectrum
from radar.local_cache import local_cache
from radar.pipelines.sep_source_products import apply_ost_geomagnetic_penetration_to_sep_products
from radar.report_io import write_new_json_report
from radar.sep.model import SepModelInput
from radar.shielding.mission_grids import mission_source_models
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.resources import load_normative_shielding_tables
from radar.shielding.sep_proton import calculate_sep_proton_shielding_spectrum
from scripts.check_mission_project import check_sum
from scripts.run_stage410 import digest, load, receipt
from scripts.stage410_checks import require
from scripts.stage410_plan import BASE, CASES


def product(table):
    m = {r["key"]: r["value"] for r in table["metadata"]}
    mode, src = AssessmentMode(m["assessment_mode"]), RadiationSource(m["source"])
    kind = (
        Kind.MISSION_FLUENCE
        if mode is AssessmentMode.CUMULATIVE
        else (Kind.PEAK_FLUX if src is RadiationSource.SEP else Kind.MAXIMUM_FLUX)
    )
    s = Spectrum1D(
        x=tuple(r["x"] for r in table["rows"]),
        y=tuple(r["value"] for r in table["rows"]),
        x_unit=Unit(table["columns"][0]["unit"]),
        y_unit=Unit(table["columns"][1]["unit"]),
        bin_edges=tuple(json.loads(m["bin_edges"])),
        ordinate_basis=SpectrumOrdinateBasis(m["ordinate_basis"]),
        axis_kind=SpectrumAxisKind(m["axis_kind"]),
        particle=Particle(m["particle"]),
        species=ParticleSpecies("p", int(m["species_z"]), int(m["species_a"])),
        quantity=SpectrumQuantity(m["quantity"]),
        temporal_basis=TemporalBasis(m["temporal_basis"]),
        source=src,
        model=m["model"],
        angular_basis=AngularBasis(m["angular_basis"]),
        location=SpectrumLocation(m["location"]),
        assessment_mode=mode,
        shielding=ShieldingDescriptor(
            m["shielding_material"], float(m["shielding_areal_density_g_cm2"])
        ),
        mission_duration_s=float(m["mission_duration_s"]) if "mission_duration_s" in m else None,
        completeness=SpectrumCompleteness(m["completeness"]),
        incomplete_reasons=tuple(json.loads(m.get("incomplete_reasons", "[]"))),
    )
    return SpectrumProduct(kind, s)


def verify(products, mode, d):
    table = aggregate_output_table(products=products, mode=mode, thickness=d, hze=False)
    m = dict(table.metadata)
    require(
        table.rows and m["use"] == "report_only" and m["completeness"] == "incomplete",
        "Invalid sum",
    )
    edges = tuple(json.loads(m["bin_edges"]))
    y = tuple(r.cells[1] for r in table.rows)
    curves = [(p.spectrum.bin_edges, p.spectrum.y) for p in products]
    stats = check_sum((edges, y), curves, require_union=True)
    intervals = json.loads(m["coverage_intervals_mev"])
    for a, b in zip(edges, edges[1:]):
        sources = sorted(
            p.spectrum.source.value
            for p in products
            if p.spectrum.bin_edges[0] <= a and b <= p.spectrum.bin_edges[-1]
        )
        require(
            [i["sources"] for i in intervals if i["lower"] <= a and b <= i["upper"]] == [sources],
            "Incorrect contributors",
        )
    area = fsum(v * (b - a) for a, b, v in zip(edges[:-1], edges[1:], y, strict=True))
    require(area == float(m["integral_on_union"]), "Incorrect ledger")
    return dict(integral=area, inputs=json.loads(m["input_integrals"]), **stats)


@lru_cache(maxsize=1)
def solar_protons(case):
    # One orbit supplies both modes. The ERB selector does not enter SEP.
    cfg = case.expected()
    result = {}
    for level in (2, 4):
        source = mission_source_models(cfg, level=level)[0]
        inputs = tuple(
            p
            for p in source.calculate(SepModelInput(cfg.mission)).products
            if p.spectrum.particle is Particle.PROTON
            and p.kind in (Kind.MISSION_FLUENCE, Kind.PEAK_FLUX)
        )
        for p in apply_ost_geomagnetic_penetration_to_sep_products(
            config=cfg, products=inputs
        ).products:
            result[level, p.kind] = p.spectrum
    return result


@lru_cache(maxsize=2)
def transport(case):
    return replace(
        load_normative_shielding_tables(include_hze=False),
        mission_gl4=LocalMissionGL4.for_config(case.expected()),
    )


def replay(root, maps, case, fingerprint):
    key = case.key
    audit = receipt(root, key, fingerprint)
    attempt = load(root / "done" / f"{key}.json")["attempt"]
    path = root / key / str(attempt) / "result.json"
    wanted = {(r["depth"], r["item"]): r["table"] for r in audit["checks"] if 6 <= r["item"] <= 8}
    tables = {
        t["table_id"]: t
        for t in load(path)["calculation_result"]["output_tables"]
        if t["table_id"] in wanted.values()
    }
    cfg = case.expected()
    normalized = replace(case, model="8", mode="cumulative")
    sep = solar_protons(normalized)
    operators = transport(normalized)
    revised = False
    if case.model == "8" and case in BASE:
        report = load(maps / f"{case.orbit}.json")
        require(
            report["version"] == McIlwainAe8Ap8ErbModel.version and report["orbit"] == case.orbit,
            "Unexpected map revision",
        )
        kind = "mission_fluence" if case.mode == "cumulative" else "maximum_flux"
        incident = report["grids"][0]["spectra"]["proton " + kind]
        previous = audit["belts"]["proton"]
        require(all(incident[k] == previous[k] for k in ("edges", "x", "unit")), "Wrong AP8 grid")
        revised = incident["y"] != previous["y"]
    rows = []
    for d in case.depths:
        inputs = [product(tables[wanted[d, i]]) for i in (6, 7, 8)]
        original = verify(inputs, cfg.assessment_mode, d)
        row = dict(depth=d, archived_inputs=original)
        if revised:
            incoming = replace(
                inputs[2].spectrum,
                location=SpectrumLocation.ON_ORBIT,
                shielding=None,
                x=tuple(incident["x"]),
                y=tuple(incident["y"]),
                bin_edges=tuple(incident["edges"]),
                model="ae8_ap8_mcilwain:proton:" + kind,
                incomplete_reasons=("Diagnostic replay of the v6 AP8 grid",),
            )
            shielded = calculate_erb_proton_shielding_spectrum(
                spectrum=incoming, tables=operators, thickness_g_cm2=d
            ).total
            inputs[2] = SpectrumProduct(inputs[2].kind, shielded)
        sk = inputs[0].kind
        primary = calculate_sep_proton_shielding_spectrum(
            spectrum=sep[2, sk], tables=operators, thickness_g_cm2=d
        ).total
        inputs[0] = SpectrumProduct(sk, primary)
        row["current"] = verify(inputs, cfg.assessment_mode, d)
        rows.append(row)
    return dict(
        case=key,
        project_sha256=audit["sha256"],
        rows=rows,
        revised_ap8=revised,
        sep_integrals=[sep[level, sk].integral_conserved() for level in (2, 4)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("maps", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fingerprint = digest(args.queue / "manifest.json")
    with local_cache(args.output / "cache"):
        for case in CASES.values():
            report = replay(args.queue, args.maps, case, fingerprint)
            write_new_json_report(args.output / f"{case.key}.json", report)
            print(case.key, len(report["rows"]), flush=True)


if __name__ == "__main__":
    main()
