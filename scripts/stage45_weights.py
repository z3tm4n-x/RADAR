"""Step 4.5: shared GL4 panels for point spectra and native AP8 bin averages."""

from __future__ import annotations

from collections import defaultdict
from math import fsum, isclose, isfinite

from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts.stage4_secondary_batch_operator import Row, Weights
from scripts.stage4_secondary_panel_batch import panel_weights


def _panels(row: Row) -> list[Row]:
    if row["source"] != "ap8":
        if row["ordinate_basis"] != "point_sample" or row.get("edges_mev") is not None:
            raise ValueError("Expected an unbinned differential point spectrum.")
        return [row]

    edges = row.get("edges_mev")
    if (
        row["ordinate_basis"] != "bin_average"
        or not edges
        or not row["x"]
        or len(edges) != len(row["x"]) + 1
        or len(row["x"]) != len(row["y"])
        or not all(a < x < b for a, x, b in zip(edges, row["x"], edges[1:]))
    ):
        raise ValueError("Expected AP8 bin averages with exact edges and interior centres.")
    # Each bin is a separate flat two-point curve. Their supports have no
    # positive-width overlap, so adjacent bins can have genuinely different
    # one-sided limits. Centres are not integration nodes or panel boundaries.
    return [
        {"x": (a, b), "y": (y, y)}
        for a, b, y in zip(edges[:-1], edges[1:], row["y"], strict=True)
    ]


def _combine(parts: list[Row]) -> Row:
    if len(parts) == 1:
        return parts[0]
    book = parts[0].copy()
    book["native_support_mev"] = (
        parts[0]["native_support_mev"][0],
        parts[-1]["native_support_mev"][1],
    )
    # All rows share the integration grid. Add only the source-specific
    # measures; common interval and unsplittable counts are never multiplied.
    for key in (
        "incident_point_integral",
        "in_response_domain",
        "entire_panel_path_outside_reaction_support",
        "outside_panel_range_domain",
        "of_which_entrance_above_reaction_max",
        "resolution_limited_incident_integral",
    ):
        book[key] = fsum(part[key] for part in parts)
    book["response_resolution_limited_panels"] = sum(
        part["response_resolution_limited_panels"] for part in parts
    )
    return book


def weights(rows: list[Row], d: float, subdivisions: int) -> tuple[Weights, list[Row]]:
    """Return one weight per (incident energy, source row), with no time multiplier."""
    if not rows or isinstance(d, bool) or not isfinite(d) or d < 0:
        raise ValueError("Expected sources and a finite nonnegative Al thickness.")
    curves: list[Row] = []
    owners: list[int] = []
    offsets = [0]
    for i, row in enumerate(rows):
        pieces = _panels(row)
        curves.extend(pieces)
        owners.extend([i] * len(pieces))
        offsets.append(len(curves))
    raw, books = panel_weights(
        curves,
        d,
        load_normative_proton_al_range_table(),
        load_normative_secondary_proton_kernel(),
        subdivisions=subdivisions,
    )
    ledger = [_combine(books[a:b]) for a, b in zip(offsets, offsets[1:])]
    merged: Weights = {}
    totals: list[list[float]] = [[] for _ in rows]
    for energy, samples in raw.items():
        by_row: dict[int, list[float]] = defaultdict(list)
        for j, weight in samples:
            by_row[owners[j]].append(weight)
        merged[energy] = [(i, fsum(terms)) for i, terms in by_row.items()]
        for i, value in merged[energy]:
            totals[i].append(value)
    for terms, book in zip(totals, ledger, strict=True):
        expected = book["in_response_domain"] if d else 0.0
        if not isfinite(expected) or not isclose(fsum(terms), expected, rel_tol=4e-14):
            raise ValueError("Regrouped GL4 weights do not conserve incident mass.")
    return merged, ledger
