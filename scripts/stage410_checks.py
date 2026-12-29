"""Step 4.10: observations of the public calculation and checks of its saved tables."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
import json
from math import fsum, isclose
from unittest.mock import patch

import numpy as np

from radar.core.products import select_products_for_assessment_mode
from radar.core.types import Particle
from radar.core.units import Unit
from radar.erb import ErbModelInput, IreneMissionErbModel, mcilwain
from radar.erb.workers import ae8_workers, erb_workers
from radar.local_cache import local_cache
from radar.pipelines.execution import MissionPipelines
from radar.project_io import read_project_file
from radar.shielding.hze_policy import load_default_catima
from radar.shielding.mission_grids import mission_source_models
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.resources import load_normative_shielding_tables
from radar.spectral_coverage import COVERAGE_TABLE_ID, spectral_coverage_table
from radar.solar_activity.model import build_calculation_solar_activity
from scripts.check_irene_grid import compare_products, compare_spectra, fast_acceptable
from scripts.check_irene_mean_al import _sources
from scripts.check_mission_project import check_sum, number
from scripts.check_stage45_identity import _zero
from scripts.stage45_erb_inputs import AP9_INDEX, OUTPUTS, _irene, _read
from scripts.stage410_plan import CALIBRATION, Case


def require(ok, message):
    if not ok:
        raise ValueError(message)


def track_stats(track):
    shell = track.shell
    valid = np.isfinite(shell) & np.isfinite(track.ratio) & (track.ratio > 0)
    values = shell[valid]
    return dict(
        field=track.field,
        points=len(shell),
        missing=int((~valid).sum()),
        min_l=float(values.min()) if values.size else None,
        max_l=float(values.max()) if values.size else None,
        below_1_5=int((values < 1.5).sum()),
        below_5_5=int((values < 5.5).sum()),
        above_5_5=int((values > 5.5).sum()),
        at_5_5=int((values == 5.5).sum()),
        ap8_domain=int(track.in_range((1, 11)).sum()),
        ae8_domain=int(track.in_range((1.2, 12)).sum()),
    )


@contextmanager
def observe():
    """Keep actual incident products for a 0 Al test, never replace solver outputs."""
    inputs, tracks = {}, []
    historical = mcilwain.historical_tracks
    ring = mcilwain.longitude_ring

    def trace_ring(*args, **kwargs):
        pair, weights = ring(*args, **kwargs)
        # Replace first-batch counts with the entire merged longitude mesh.
        tracks[:] = [track_stats(t) for t in pair]
        return pair, weights

    def trace(*args, **kwargs):
        pair = historical(*args, **kwargs)
        if not tracks:  # Base grid only. Peak refinement is not a time distribution.
            tracks.extend(track_stats(t) for t in pair)
        return pair

    def capture(method, name):
        def run(instance):
            output = method(instance)
            inputs[name] = select_products_for_assessment_mode(
                output.on_orbit_products,
                instance.config.assessment_mode,
            )
            return output

        return run

    with ExitStack() as stack:
        stack.enter_context(patch.object(mcilwain, "historical_tracks", trace))
        stack.enter_context(patch.object(mcilwain, "longitude_ring", trace_ring))
        for name in ("sep", "gcr", "erb"):
            method = getattr(MissionPipelines, name)
            stack.enter_context(patch.object(MissionPipelines, name, capture(method, name)))
        yield inputs, tracks


def zero_layer(inputs, mode):
    """Test actual operators. A zero-thickness project itself is not a legal input."""
    tables = load_normative_shielding_tables(include_hze=False)
    catima = load_default_catima()
    checks = Counter()
    for source, products in inputs.items():
        ions = {}
        for product in products:
            s = product.spectrum
            if s.particle is Particle.HZE:
                z = s.species.atomic_number
                require(z not in ions, f"{source}: duplicate ion {z}")
                ions[z] = s
            else:
                _zero(s, tables)
                checks["electron" if s.particle is Particle.ELECTRON else "proton"] += 1
        if not ions:
            continue
        cases = catima.calculate(
            products=products,
            thicknesses_g_cm2=(0.0,),
            assessment_mode=mode,
        ).cases
        require(len(cases) == len(ions) and {c.z for c in cases} == ions.keys(), "Zero ion roster")
        for c in cases:
            a, b = ions[c.z], c.energy_product.spectrum
            require(
                (a.x, a.y, a.bin_edges, a.y_unit) == (b.x, b.y, b.bin_edges, b.y_unit),
                f"{source} Z={c.z}: non-identity at 0 Al",
            )
            require(
                c.transport is not None or (c.source_zero_by_model and not any(a.y)),
                f"{source} Z={c.z}: unsupported nonzero ion",
            )
            checks["model_zero" if c.source_zero_by_model else "catima"] += 1
    require(
        checks == dict(proton=3, electron=1, catima=108, model_zero=7), f"Zero roster: {checks}"
    )
    return dict(checks)


def curve(table):
    edges = tuple(json.loads(dict(table.metadata)["bin_edges"]))
    values = tuple(number(r.cells[1]) for r in table.rows)
    require(
        values
        and len(edges) == len(values) + 1
        and min(values) >= 0
        and all(
            number(a) < number(r.cells[0]) < number(b)
            for a, b, r in zip(edges[:-1], edges[1:], table.rows, strict=True)
        ),
        f"Invalid channel: {table.table_id}",
    )
    return edges, values


def check_coverage(case, rows):
    expected = {(d, item) for d in case.depths for item in range(6, 17)}
    seen = {(r["thickness_g_cm2"], r["item"]) for r in rows}
    ids = {r["table_id"] for r in rows}
    require(
        seen == expected and len(rows) == len(ids) == len(expected) and all(ids),
        "Missing or duplicate required spectra",
    )
    for r in rows:
        i = r["item"]
        role = (
            "diagnostic_peak_envelope"
            if case.mode == "peak" and i in (9, 16)
            else "diagnostic_proton_let"
            if i in (13, 14, 15)
            else "assessment"
        )
        require(r["mode"] == case.mode and r["role"] == role, "Wrong mode or role")
        require(
            r["status"] == "available" or (r["status"] == "incomplete" and r["reason"]),
            f"Missing coverage or reason: {r['table_id']}",
        )


def audit(case, path, inputs, tracks):
    cfg = case.expected()
    project = read_project_file(path)
    # The frozen 4.10 series predates the versioned result envelope.
    result = project.archived_result if project.has_legacy_result else project.calculation_result
    require(
        project.calculation_config == cfg
        and result is not None
        and result.config == cfg
        and not result.has_errors(),
        "Config drift or calculation error",
    )
    pins = {k: v for e in result.log.entries for k, v in e.details}
    require(
        pins.get("mission_grid") == "v3_level2" and pins.get("mission_gl4_sha256"),
        "Missing mission grid or GL4 fingerprint",
    )
    tables = {t.table_id: t for t in result.output_tables}
    cov = tables[COVERAGE_TABLE_ID]
    require(
        len(tables) == len(result.output_tables) and cov == spectral_coverage_table(result),
        "Duplicate IDs or stale coverage",
    )
    rows = [dict(zip((c.key for c in cov.columns), r.cells, strict=True)) for r in cov.rows]
    check_coverage(case, rows)
    incident, belts, support = {}, {}, {}
    for source, products in inputs.items():
        for product in products:
            s = product.spectrum
            z = (
                s.species.atomic_number
                if s.particle is Particle.HZE
                else int(s.particle is Particle.PROTON)
            )
            require((source, z) not in incident, f"Repeated incident spectrum: {source}, Z={z}")
            incident[source, z] = s
    require(len(incident) == 119, f"Unexpected on-orbit roster: {len(incident)}")
    for table in result.output_tables:
        m = dict(table.metadata)
        if m.get("location") != "on_orbit":
            continue
        src = m["source"]
        z = int(m["species_z"]) if m["particle"] == "hze" else int(m["particle"] == "proton")
        s = incident.pop((src, z))
        require(
            m["assessment_mode"] == case.mode
            and table.columns[1].unit == s.y_unit.value
            and len(table.rows) == len(s.x)
            and all(
                r.cells == (x, y) and number(y) >= 0
                for r, x, y in zip(table.rows, s.x, s.y, strict=True)
            ),
            f"On-orbit output mismatch: {table.table_id}",
        )
        if src == "erb":
            particle = m["particle"]
            belts[particle] = dict(x=s.x, y=s.y, unit=s.y_unit.value, edges=s.bin_edges)
            support[particle] = {k: v for k, v in m.items() if k.startswith(("radbelt_", "irene_"))}
            if case.model == "9":
                require(
                    m["irene_window"] == "representative_turns"
                    and isclose(
                        float(m["irene_quadrature_weight_sum_s"]),
                        case.years * 31557600,
                        rel_tol=1e-12,
                    ),
                    "Preview or wrong time weights",
                )
            else:
                require(len(tracks) == 2 and "radbelt_map_support" in m, "No actual map traces")
    require(not incident and set(belts) == {"proton", "electron"}, "Missing on-orbit outputs")
    curves, checks = {}, []
    peak = case.mode == "peak"
    for r in rows:
        d, i = r["thickness_g_cm2"], r["item"]
        t = tables[r["table_id"]]
        meta = dict(t.metadata)
        units = (
            (Unit.MEV, Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE)
            if i <= 10
            else (Unit.LET, Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE)
        )
        require(
            tuple(c.unit for c in t.columns) == tuple(u.value for u in units)
            and meta["source"] == r["source"]
            and meta["assessment_mode"] == case.mode,
            f"Source, units or mode: {t.table_id}",
        )
        edges, y = curves[d, i] = curve(t)
        checks.append(
            dict(
                depth=d,
                item=i,
                table=t.table_id,
                status=r["status"],
                bins=len(y),
                zero_bins=y.count(0),
                integral=fsum(
                    v * (b - a) for v, a, b in zip(y, edges[:-1], edges[1:], strict=True)
                ),
            )
        )
    sums = []
    for d in case.depths:
        for i, parts in ((9, (6, 7, 8)), (16, (11, 12))):
            sums.append(
                dict(
                    depth=d,
                    item=i,
                    **check_sum(curves[d, i], [curves[d, j] for j in parts], require_union=i == 9),
                )
            )
    return dict(
        status_counts=dict(Counter(r["status"] for r in rows)),
        checks=checks,
        sums=sums,
        incident_count=119,
        zero_layer=zero_layer(inputs, cfg.assessment_mode),
        tracks=tracks,
        support=support,
        belts=belts,
        gl4=pins["mission_gl4_sha256"],
        normative_export_allowed=False,
    )


def fast_vs_dense(name, paired, cache, workers):
    """Compare the two saved modes with an all-turn control, not a second fast call."""
    cfg = replace(
        Case(name, "9", "peak").expected(),
        irene_fast=False,
        irene_fast_group=1,
        irene_full_mission=True,
    )
    sample = {}
    for mode, kind in (("peak", "maximum_flux"), ("cumulative", "mission_fluence")):
        run = paired[mode]
        require(run["case"] == Case(name, "9", mode).key, "Mismatched fast output")
        for species in ("proton", "electron"):
            record = run["belts"][species]
            row = sample.setdefault(species, {"x": record["x"]})
            require(row["x"] == record["x"] and record["edges"] is None, "Different IRENE grids")
            row[kind] = record["y"]
    if name in CALIBRATION:
        matrix = _read(OUTPUTS / "irene_43_matrix_v3.json", AP9_INDEX)
        key = matrix["runs"][name + "2"]
        ref = _read(OUTPUTS / f"irene_43_{name}_2_v3.json", key, canonical=True)
        _irene(ref, name)
        require(
            ref["orbit"] == asdict(cfg.orbit)
            and ref["mission"] == asdict(cfg.mission)
            and ref["scale"] == 2
            and ref["model"] == IreneMissionErbModel.version,
            "Mismatched reference",
        )
        reference = _sources(name, ref["spectra"])
        provenance = dict(origin="step43_scale2", sha256=key)
    else:
        with local_cache(cache), erb_workers(workers):
            full = IreneMissionErbModel(scale=2).calculate(ErbModelInput(cfg))
        meta = dict(full.method_metadata)
        require(
            meta["irene_window"] == "full_mission" and meta["irene_time_scale"] == "2",
            "Expected dense all-turn control",
        )
        reference = {
            f"{p.spectrum.particle.value} {p.kind.value}": p.spectrum
            for p in full.products
            if p.kind.value in ("maximum_flux", "mission_fluence")
        }
        provenance = dict(origin="local_scale2", metadata=meta)
    require(len(reference) == 4, "Missing reference species or mode")
    tables = replace(
        load_normative_shielding_tables(include_hze=False),
        mission_gl4=LocalMissionGL4.for_config(cfg),
    )
    stats = compare_spectra(
        dict(seconds=cfg.mission.lifetime_years * 31557600, spectra=sample), reference, tables
    )
    rows = stats["comparisons"]
    require(len(rows) == 44, "Incomplete Al comparisons")
    return dict(
        orbit=name,
        reference=provenance,
        dense={k: dict(x=s.x, y=s.y, unit=s.y_unit.value) for k, s in reference.items()},
        fast_sha256={k: v["sha256"] for k, v in paired.items()},
        within_fast_target={
            kind: fast_acceptable([r for r in rows if r["kind"] == kind])
            for kind in stats["by_mode"]
        },
        **stats,
    )


def refine_maps(name, paired, cache, workers):
    """Same solar inputs, native bin edges and peak search; double both grid axes."""
    cfg = Case(name, "8", "peak").expected()
    _, _, base = mission_source_models(cfg)
    refined = replace(
        base, anomaly_samples=2 * base.anomaly_samples, node_samples=2 * base.node_samples
    )
    with local_cache(cache), ae8_workers(workers):
        run = refined.calculate(ErbModelInput(cfg, build_calculation_solar_activity(cfg)))
    candidate, reference, support = {}, {}, {}
    for product in run.products:
        kind = product.kind.value
        if kind not in ("maximum_flux", "mission_fluence"):
            continue
        mode = "peak" if kind == "maximum_flux" else "cumulative"
        s = product.spectrum
        species = s.particle.value
        label = f"{species} {kind}"
        require(paired[mode]["case"] == Case(name, "8", mode).key, "Wrong RADBELT input")
        original = paired[mode]["belts"][species]
        require(
            tuple(original["x"]) == s.x
            and tuple(original["edges"]) == s.bin_edges
            and original["unit"] == s.y_unit.value,
            f"RADBELT grid mismatch: {label}",
        )
        candidate[label] = replace(s, y=tuple(original["y"]))
        reference[label] = s
        support[label] = {
            k: v for k, v in s.transformation_chain[-1].parameters if k.startswith("radbelt_")
        }
    tables = replace(
        load_normative_shielding_tables(include_hze=False),
        mission_gl4=LocalMissionGL4.for_config(cfg),
    )
    stats = compare_products(candidate, reference, tables)
    require(len(stats["comparisons"]) == 44, "Incomplete RADBELT comparisons")
    return dict(
        orbit=name,
        source_sha256={k: v["sha256"] for k, v in paired.items()},
        reference=dict(run.method_metadata),
        refined_support=support,
        **stats,
    )
