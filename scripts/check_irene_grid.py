"""Compare diagnostic IRENE grids against the pinned five-year scale=2 archive."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from radar.core.types import Particle
from radar.erb.irene import IreneMissionErbModel, _utc_peak_times
from radar.erb.proton_let import calculate_erb_proton_let_diagnostic
from radar.erb.shielding import (
    calculate_erb_electron_shielding_spectrum,
    calculate_erb_proton_shielding_spectrum,
)
from radar.report_io import write_new_json_report
from radar.shielding.mission_local import LocalMissionGL4
from radar.shielding.resources import load_normative_shielding_tables
from scripts.check_erb_sampling import compare
from scripts.check_irene_full import _setup, _signature
from scripts.check_irene_mean_al import DEPTHS, _sources
from scripts.sample_irene_grid import OFFSET, SCHEMA, grid
from scripts.stage45_erb_inputs import AP9_INDEX, ORBITS, OUTPUTS, _irene, _read


def fast_acceptable(rows):
    """Engineering-only 10% screen, independent of the strict convergence test."""
    scored = False
    for row in rows:
        if row["zero_switches"] or row["integral_switch"]:
            return False
        if row["channels"] == row["both_zero"]:
            continue
        for field in ("integral_pct", "channel_pct"):
            value = row[field]
            if value is None or not 0 <= value <= 10:
                return False
        scored = True
    return scored


def _transport(src, depth, tables):
    if depth == 0:
        return {"incident": src}
    if src.particle == Particle.PROTON:
        protons = calculate_erb_proton_shielding_spectrum(
            spectrum=src, thickness_g_cm2=depth, tables=tables
        )
        diagnostic = calculate_erb_proton_let_diagnostic(protons.total, tables.proton_si_let)
        return {"total": protons.total, "secondary": protons.secondary, "let": diagnostic.spectrum}
    electrons = calculate_erb_electron_shielding_spectrum(
        spectrum=src, thickness_g_cm2=depth, tables=tables
    )
    return {"primary": electrons.primary}


def _difference(src, ref):
    if (
        src.bin_edges != ref.bin_edges
        or src.x_unit != ref.x_unit
        or src.particle != ref.particle
        or src.quantity != ref.quantity
    ):
        raise ValueError("Incompatible spectral axes or quantities.")

    def values(s):
        return dict(x=s.x, y=s.y, unit=s.y_unit, integral=s.integral_conserved())

    diff = compare(values(src), values(ref))
    both = len(diff["both_zero_mev"])
    return dict(
        integral_pct=diff["integral_percent"],
        channel_pct=diff["max_node_percent"],
        worst_x=diff["worst_energy_mev"],
        x_unit=ref.x_unit.value,
        both_zero=both,
        channels=len(ref.x),
        failed=diff["failed_nodes"],
        zero_switches=len(diff["zero_transitions_mev"]),
        integral_switch=diff["integral_zero_transition"],
    )


def _candidate(data, reference):
    result = {}
    for label, src in reference.items():
        species, kind = label.split()
        item = data["spectra"][species]
        y = np.asarray(item[kind], dtype=float)
        if (
            tuple(item["x"]) != src.x
            or y.shape != (len(src.x),)
            or not np.isfinite(y).all()
            or np.any(y < 0)
        ):
            raise ValueError(f"{label}: invalid grid or samples.")
        if kind == "mission_fluence" and np.any(
            y > np.asarray(item["maximum_flux"]) * data["seconds"] * (1 + 1e-12)
        ):
            raise ValueError(f"{label}: fluence above maximum times mission duration.")
        result[label] = replace(src, y=tuple(y.tolist()))
    return result


def summary(rows):
    """No percentage for a joint zero. A one-sided zero is never a pass."""
    transitions = sum(r["zero_switches"] for r in rows)
    failures = sum(r["failed"] for r in rows)
    integrals = [r["integral_pct"] for r in rows if r["integral_pct"] is not None]
    nodes = [r["channel_pct"] for r in rows if r["channel_pct"] is not None]
    verdict = None
    if failures or transitions or any(r["integral_switch"] for r in rows):
        verdict = False
    elif integrals and nodes:
        verdict = max(integrals) < 1 and max(nodes) < 1
    return dict(
        integral_pct=max(integrals, default=None),
        channel_pct=max(nodes, default=None),
        nonzero_integrals=len(integrals),
        joint_zero=sum(r["both_zero"] for r in rows),
        channels=sum(r["channels"] for r in rows),
        failed_channels=failures,
        zero_switches=transitions,
        below_one_percent=verdict,
    )


def assess(path: Path, deadline: float = 0):
    # Only an incoming diagnostic file can still be in flight. A missing or
    # malformed reference / transport asset must fail immediately.
    while True:
        try:
            data = json.loads(path.read_bytes())
            break
        except (FileNotFoundError, json.JSONDecodeError):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise
            sleep(min(5.0, remaining))
    digest = data.pop("sha256")
    name, factor = data["name"], data["factor"]
    if _signature(data) != digest or name not in ORBITS or data["schema"] != SCHEMA:
        raise ValueError("Invalid grouped mission report.")
    cfg, epoch, seconds = _setup(name)
    mid, dt, count = grid(cfg.orbit, seconds, factor)
    if (
        data["orbit"] != asdict(cfg.orbit)
        or data["epoch"] != epoch
        or data["seconds"] != seconds
        or data["model"] != IreneMissionErbModel.version
        or data["per_turn"] != count
        or data["rows"] != len(mid)
        or data["max_dt"] != dt.max()
        or data["offset"] != OFFSET
        or data["probes"] < len(_utc_peak_times(seconds, OFFSET))
    ):
        raise ValueError("Incompatible orbit, time grid or probes.")
    matrix = _read(OUTPUTS / "irene_43_matrix_v3.json", AP9_INDEX)
    key = matrix["runs"][name + "2"]
    run = _read(OUTPUTS / f"irene_43_{name}_2_v3.json", key, canonical=True)
    _irene(run, name)
    if run["orbit"] != data["orbit"] or run["mission"] != asdict(cfg.mission):
        raise ValueError("Orbit or mission mismatch with reference.")
    tables = replace(
        load_normative_shielding_tables(include_hze=False),
        mission_gl4=LocalMissionGL4.for_config(cfg),
    )
    return dict(
        name=name,
        factor=factor,
        reference_sha256=key,
        candidate_sha256=digest,
        reference_rows=int(run["metadata"]["irene_total_samples"]),
        rows=data["rows"],
        probes=data["probes"],
        per_turn=count,
        max_dt=data["max_dt"],
        cold_seconds=None if data["cached_blocks"] else data["elapsed"],
        **compare_spectra(data, _sources(name, run["spectra"]), tables),
    )


def compare_spectra(data, reference, tables):
    """Apply the same current transport and per-channel test to any sampling design."""
    candidate = _candidate(data, reference)
    return compare_products(candidate, reference, tables)


def compare_products(candidate, reference, tables):
    """Transport paired spectra. Preserve native AP8/AE8 bin edges if supplied."""
    if candidate.keys() != reference.keys() or len(candidate) != 4:
        raise ValueError("Missing or extra species/mode in belt comparison.")
    rows = []
    for label, src in candidate.items():
        species, kind = label.split()
        for depth in DEPTHS:
            baseline = _transport(reference[label], depth, tables)
            for part, spectrum in _transport(src, depth, tables).items():
                rows.append(
                    dict(
                        species=species,
                        kind=kind,
                        depth=depth,
                        part=part,
                        **_difference(spectrum, baseline[part]),
                    )
                )
    return dict(
        comparisons=rows,
        all_products=summary(rows),
        normative_export_allowed=False,
        by_mode={
            k: summary([r for r in rows if r["kind"] == k])
            for k in ("maximum_flux", "mission_fluence")
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Bounded wait for an active sample_irene_grid batch (total).",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() in {p.resolve() for p in args.cases}:
        raise ValueError("Choose a new, distinct output file.")
    deadline = monotonic() + args.wait_seconds
    reports = []
    for path in args.cases:
        result = assess(path, deadline)
        reports.append(result)
        print(path.name, result["cold_seconds"], result["by_mode"], flush=True)
    write_new_json_report(args.output, reports)


if __name__ == "__main__":
    main()
