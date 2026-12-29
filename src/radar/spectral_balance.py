"""Check saved spectral sums by overlap, independently of the density summation."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
import json
from math import fsum, isclose, isfinite

from radar.core.aggregate_spectral_bins import _representable_groups
from radar.output_tables import OutputTable

Grid = tuple[float, ...]
Curve = tuple[Grid, Grid]


def number(value: object) -> float:
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"Non-numeric spectral value: {value!r}")
    return float(value)


def compare(actual: float, expected: float, label: str) -> float:
    if (
        min(actual, expected) < 0
        or not isfinite(actual)
        or not isfinite(expected)
        or not isclose(actual, expected, rel_tol=2e-11)
    ):
        raise ValueError(f"{label}: {actual} vs {expected}")
    return abs(actual - expected) / expected if expected else 0.0


def check_sum(
    total: Curve, inputs: list[Curve], *, require_union: bool = False,
) -> dict[str, int | float | None]:
    """Compare counts by interval overlap. Two zero counts have no relative error."""
    edges, y = total
    if require_union:
        # Item 9 convergence is evaluated on these exact intervals. An equal
        # number of bins and an equal integral do not identify their edges.
        knots = {x for axis, _ in inputs for x in axis}
        raw = tuple(sorted(knots))
        if edges != raw and edges != tuple(raw[i] for i in _representable_groups(raw)):
            raise ValueError("Wrong proton sum edges on the union of source windows.")
        if any(not any(e[0] <= a and b <= e[-1] for e, _ in inputs)
               for a, b in zip(raw, raw[1:])):
            raise ValueError("Gap in proton support.")
        compare(
            fsum(v * (b - a) for a, b, v in zip(edges[:-1], edges[1:], y, strict=True)),
            fsum(v * (b - a) for e, values in inputs
                 for a, b, v in zip(e[:-1], e[1:], values, strict=True)),
            "proton integral",
        )
    elif edges[0] != max(e[0] for e, _ in inputs) or edges[-1] != min(e[-1] for e, _ in inputs):
        raise ValueError("Wrong common support.")
    both_zero = 0
    errors = []
    for a, b, v in zip(edges[:-1], edges[1:], y, strict=True):
        expected = fsum(
            values[j] * max(0.0, min(b, e[j + 1]) - max(a, e[j]))
            for e, values in inputs
            for j in range(max(0, bisect_right(e, a) - 1), min(len(values), bisect_right(e, b)))
        )
        actual = v * (b - a)
        if actual == expected == 0:
            both_zero += 1
        else:
            errors.append(compare(actual, expected, "sum"))
    return dict(
        sum_positive_bins=len(errors),
        sum_both_zero_bins=both_zero,
        sum_max_relative=max(errors, default=None),
    )


def _curve(table: OutputTable) -> Curve:
    axis = json.loads(dict(table.metadata).get("bin_edges", "null"))
    if (not isinstance(axis, list) or not table.rows or len(axis) != len(table.rows) + 1
            or [c.key for c in table.columns] != ["x", "value"]):
        raise ValueError(f"{table.table_id}: нет проверяемой сетки спектра.")
    edges = tuple(number(x) for x in axis)
    values = tuple(number(r.cells[1]) for r in table.rows)
    if min(values) < 0 or any(
        not a < number(r.cells[0]) < b
        for r, a, b in zip(table.rows, edges[:-1], edges[1:], strict=True)
    ):
        raise ValueError(f"{table.table_id}: недопустимое значение или границы спектра.")
    return edges, values


def verify_sums(receipt: OutputTable, tables: Mapping[str, OutputTable]) -> None:
    """Check only computed aggregates, including sums of incomplete contributions."""
    keys = [c.key for c in receipt.columns]
    by_depth: dict[float, dict[int, OutputTable]] = {}
    for row in receipt.rows:
        fields = dict(zip(keys, row.cells, strict=True))
        key = fields["table_id"]
        if isinstance(key, str) and key in tables:
            depth = number(fields["thickness_g_cm2"])
            by_depth.setdefault(depth, {})[int(number(fields["item"]))] = tables[key]
    for depth, group in by_depth.items():
        for item, parts in ((9, (6, 7, 8)), (16, (11, 12))):
            if item not in group or not group[item].rows:
                continue
            try:
                inputs = [_curve(group[n]) for n in parts]
                check_sum(_curve(group[item]), inputs, require_union=item == 9)
            except (KeyError, ValueError, OverflowError) as exc:
                raise ValueError(f"Ошибка баланса №{item}, Al {depth:g} г/см²: {exc}") from exc
