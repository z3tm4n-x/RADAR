"""Re-integrate saved CATIMA spectra; no call to transport, LET or summation code.

Checks the current engineering grids, not the physical predictions of the models.
Each file must have full tabular evidence, including explicit model zeros.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import fsum, isfinite
from pathlib import Path

from radar.core.result import CalculationResult
from radar.gcr.parameters import get_ost_gcr_ion_parameters
from radar.output_tables import OutputTable, TableCell
from radar.project_io import read_project_file
from radar.sep.model import _load_ost_sep_hze_ion_records


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"Ion balance: {label}")


def number(value: TableCell) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError(f"Missing or invalid count: {value!r}")
    return float(value)


@dataclass(frozen=True)
class Curve:
    edges: tuple[float, ...]
    counts: tuple[float, ...]

    @property
    def area(self) -> float:
        return fsum(self.counts)


def integrate(table: OutputTable, *, incident: bool, let: bool, peak: bool) -> Curve:
    """Point trapezoids on orbit; exact rectangles with the stored bin edges after Al."""
    meta = dict(table.metadata)
    unit = "MeV*cm^2/mg" if let else "MeV/nucleon"
    density = ("cm^-2 s^-1" if peak else "cm^-2") + f" ({unit})^-1"
    require([(c.key, c.unit) for c in table.columns] == [("x", unit), ("value", density)], table.table_id)
    x = tuple(number(row.cells[0]) for row in table.rows)
    y = tuple(number(row.cells[1]) for row in table.rows)
    if incident:
        require(meta["ordinate_basis"] == "point_sample" and len(x) > 1, table.table_id)
        edges = x
        y = tuple((a + b) * 0.5 for a, b in zip(y, y[1:]))
    else:
        require(meta["ordinate_basis"] == "bin_average" and bool(y), table.table_id)
        edges = tuple(number(e) for e in json.loads(meta["bin_edges"]))
        require(len(edges) == len(y) + 1 and all(a < v < b for a, v, b in zip(edges, x, edges[1:])),
                table.table_id)
    require(all(b > a for a, b in zip(edges, edges[1:])), table.table_id)
    return Curve(edges, tuple((b - a) * v for a, b, v in zip(edges, edges[1:], y)))


def difference(a: float, b: float, label: str) -> float:
    require(isfinite(a) and isfinite(b) and a >= 0 and b >= 0, label)
    error = abs(a - b) / max(a, b) if a or b else 0.
    require(error <= 1e-10, f"{label}: {a} != {b}")
    return error


def check_sum(total: Curve, parts: list[Curve], label: str) -> tuple[float, int, int]:
    require(bool(parts) and all(t.edges == total.edges for t in parts), label)
    errors = [difference(value, fsum(row), f"{label} bin {i}") for i, (value, *row) in enumerate(
        zip(total.counts, *(t.counts for t in parts), strict=True)
    )]
    return max(errors), len(errors), total.counts.count(0.)


def balance(row: dict[str, TableCell], entry: Curve, energy: Curve, let: Curve, label: str) -> float:
    def get(name: str) -> float:
        return number(row[name + "_integral"])

    supported = get("supported_exit")
    return max(
        difference(entry.area, get("source"), label),
        difference(energy.area, get("represented"), label),
        difference(let.area, get("mapped_let"), label),
        difference(entry.area, fsum((supported, get("outside_al_domain"),
                                      get("unresolved_low_residual"))), label),
        difference(supported, fsum((energy.area, get("below_output_window"),
                                    get("above_output_window"))), label),
        difference(supported, fsum((let.area, get("outside_si_domain"),
                                    get("below_let_window"), get("above_let_window"))), label),
    )


def audit(result: CalculationResult) -> dict[str, object]:
    mode = result.config.assessment_mode.value
    peak = mode == "peak"
    depths = result.config.shielding.thicknesses_g_cm2
    rosters = {
        "sep": {r.z: (r.symbol, round(r.mass_number), True)
                for r in _load_ost_sep_hze_ion_records() if r.relative_abundance > 0},
        "gcr": {r.z: (r.symbol, round(r.mass_number), r.c > 0)
                for r in get_ost_gcr_ion_parameters().values() if r.z > 1},
    }
    ledgers: dict[tuple[str, float], dict[int, dict[str, TableCell]]] = {}
    curves: dict[tuple[str, float | None, int, bool], Curve] = {}
    for t in result.output_tables:
        m = dict(t.metadata)
        if t.table_id.endswith("_support_ledger"):
            key = t.table_id.split("_")[0], float(m["thickness_g_cm2"])
            require(key not in ledgers and m["assessment_mode"] == mode
                    and m["hze_backend"] == "catima_bounded", t.table_id)
            rows = [dict(zip((c.key for c in t.columns), row.cells, strict=True)) for row in t.rows]
            ledgers[key] = {int(number(row["z"])): row for row in rows}
            require(len(ledgers[key]) == len(rows) and all(type(row["z"]) is int for row in rows), t.table_id)
            continue
        if m.get("particle") != "hze":
            continue
        src = m["source"]
        require(m["assessment_mode"] == mode and m["angular_basis"] == "omnidirectional_4pi", t.table_id)
        require(m["location"] in {"on_orbit", "behind_shield"}, t.table_id)
        d = None if m["location"] == "on_orbit" else float(m["shielding_areal_density_g_cm2"])
        let = m.get("let_role") in {"hze_species", "hze_direct_ion"}
        z = int(m.get("species_z", "0"))
        if src in rosters:
            axis = "linear_energy_transfer" if let else "kinetic_energy_per_nucleon"
            require(m["axis_kind"] == axis and (d is None or m["hze_backend"] == "catima_bounded"), t.table_id)
            if z:
                symbol, mass, _ = rosters[src][z]
                require(m["species_symbol"] == symbol and int(m["species_a"]) == mass, t.table_id)
            if let:
                require(m["let_role"] == ("hze_species" if z else "hze_direct_ion"), t.table_id)
            require(m["species_aggregate"] == ("false" if z else "true"), t.table_id)
            temporal = ("sep_peak" if src == "sep" else "source_maximum") if peak else "mission_total"
            require(m["temporal_basis"] == temporal, t.table_id)
        else:
            semantics = "sum_of_source_peak_envelopes" if peak else "mission_fluence_sum"
            require(src == "sep+gcr" and m["required_product"] == "all_hze_let"
                    and m["temporal_semantics"] == semantics, t.table_id)
        idx = src, d, z, let
        require(idx not in curves, f"duplicate {idx}")
        curves[idx] = integrate(t, incident=d is None, let=let, peak=peak)

    worst = worst_sum = 0.
    active = zeros = bins = joint_zeros = 0
    for depth in depths:
        sums = []
        for src, roster in rosters.items():
            ledger = ledgers.pop((src, depth))
            label = f"{src} Al={depth}"
            require(ledger.keys() == roster.keys(), label)
            parts = []
            for z, (_, _, enabled) in roster.items():
                entry, row = curves[src, None, z, False], ledger[z]
                kind = ("peak_flux" if src == "sep" else "maximum_flux") if peak else "mission_fluence"
                require(row["kind"] == kind, label)
                if not enabled:
                    require(row["input_case"] == "model_zero" and entry.area == number(row["source_integral"]) == 0,
                            f"{label} Z={z}")
                    zeros += 1
                    continue
                require(row["input_case"] == "transported" and str(row["dataset_ref"]).endswith(f";Z={z}"),
                        f"{label} Z={z} missing or mismatched")
                energy, let_curve = (curves.pop((src, depth, z, flag)) for flag in (False, True))
                worst = max(worst, balance(row, entry, energy, let_curve, f"{label} Z={z}"))
                active += 1
                parts.append(let_curve)
            total = curves.pop((src, depth, 0, True))
            sums.append(total)
            error, n, blank = check_sum(total, parts, label)
            worst_sum, bins, joint_zeros = max(worst_sum, error), bins + n, joint_zeros + blank
        error, n, blank = check_sum(curves.pop(("sep+gcr", depth, 0, True)), sums, f"Al={depth}")
        worst_sum, bins, joint_zeros = max(worst_sum, error), bins + n, joint_zeros + blank
    require(not ledgers and len(curves) == sum(map(len, rosters.values())), "unexpected tables")
    return dict(mode=mode, depths=depths, active=active, model_zero=zeros, max_balance_relative=worst,
                max_sum_relative=worst_sum, positive_sum_bins=bins - joint_zeros, joint_zeros=joint_zeros)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path, nargs="+")
    for path in parser.parse_args().projects:
        result = read_project_file(path).calculation_result
        if result is None:
            parser.error(f"{path}: expected a verified current calculation")
        try:
            report = audit(result)
        except (KeyError, ValueError) as exc:
            parser.error(f"{path}: missing or inconsistent ion data: {exc}")
        print(json.dumps({"project": path.name, **report}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
