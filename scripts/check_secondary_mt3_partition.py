"""Bin-additivity diagnostic for the TENDL-supported part of secondary-proton transport."""

from __future__ import annotations

import argparse
from math import fsum, isclose, sqrt
from pathlib import Path
from typing import Any

from radar.shielding import proton_al_secondary as inner
from radar.validation.report_io import write_new_json_report
from radar.validation.secondary_mt3_partition import ProtonTransportTables, split_mt3_mapping


def run() -> dict[str, Any]:
    tables = ProtonTransportTables.load()
    stop, kernel = tables.proton_al_range, tables.secondary_proton_kernel
    xs = kernel.nonelastic_cross_section
    if xs is None or xs.incident_energy_support is None:
        raise ValueError("MT3 support unavailable.")
    optical = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=xs
    )
    if optical is None:
        raise ValueError("Cannot integrate secondary survival.")
    endpoints = {
        str(p.mt): max(g[-1] for g in p.emitted_energy_mev_by_incident) for p in kernel.products
    }
    if len(endpoints) != 10 or max(endpoints.values()) >= xs.incident_energy_support.maximum_mev:
        raise ValueError("Retained PDF birth support changed; review unsupported contributions.")
    rows = []
    for r in (0.0, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 1.5, 3.0, 5.0, 10.0):
        grids = []
        for edges in ((100.0, 200.0), (100.0, sqrt(20000.0), 200.0)):
            mappings = inner._secondary_exit_mappings(
                output_edges_mev=edges,
                output_centers_mev=tuple(sqrt(a * b) for a, b in zip(edges, edges[1:])),
                residual_thickness_g_cm2=r,
                stopping_table=stop,
                cross_section_table=xs,
            )
            if mappings.range_domain_bins or len(mappings.mappings) != len(edges) - 1:
                raise ValueError("Birth mapping outside table.")
            grids.append(mappings.mappings)
        for energy in (30.0, 80.0, 120.0, 150.0, 170.0, 190.0, 199.0):
            products = inner._active_secondary_products_at_incident_energy(
                kernel=kernel, incident_energy_mev=energy
            )

            def value(m: inner._SecondaryExitMapping) -> float:
                return inner._integrated_secondary_source_to_exit_per_g_cm2(
                    active_products=products,
                    nonelastic_cross_section=xs,
                    optical_depth_table=optical,
                    mapping=m,
                    stopping_table=stop,
                    reuse_birth_survival_partition=True,
                )

            results = []
            for grid in grids:
                pieces = tuple(sub for m in grid for sub in split_mt3_mapping(m, stop, xs))
                results.append(
                    {
                        "legacy": fsum(value(m) for m in grid),
                        "covered": fsum(value(p) for p in pieces if p.attenuation_supported),
                        "unsupported_unit_survival": fsum(
                            value(p) for p in pieces if not p.attenuation_supported
                        ),
                    }
                )
            parent, children = results
            if (
                parent["unsupported_unit_survival"]
                or children["unsupported_unit_survival"]
                or not isclose(parent["covered"], children["covered"], rel_tol=5e-12)
            ):
                raise ValueError("Sub-bin partition not closed on represented PDF data.")
            rows.append(
                {
                    "production_mev": energy,
                    "remaining_al_g_cm2": r,
                    "parent": parent,
                    "two_children": children,
                }
            )
    return {
        "schema": "radar.secondary.mt3-supported-birth-partition.v1",
        "status": "INCOMPLETE",
        "normative_export_allowed": False,
        "exit_interval_mev": [100, 200],
        "model_frame": "retained MF6 CM spectrum treated as LAB; no new reaction model",
        "counts_unit": "(g/cm2)^-1 per primary at production depth",
        "mt3_support_mev": [
            xs.incident_energy_support.minimum_mev,
            xs.incident_energy_support.maximum_mev,
        ],
        "maximum_birth_grid_mev_by_mt": endpoints,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_new_json_report(parser.parse_args().output, run())
