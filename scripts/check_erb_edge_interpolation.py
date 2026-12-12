"""Leave one interior L-shell out to challenge ERB boundary interpolation.

Diagnostic only. Neither candidate is the Appendix E.3 operator or an
implementation of ESA-TRARA. No model or magnetic coordinates are modified.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

from radar.erb.ost_tables import OstErbFluxTable, OstErbShell, load_ost_erb_appendix_a_tables
from radar.validation.report_io import write_new_json_report


def _angle(b: np.ndarray, top: np.ndarray | float) -> np.ndarray:
    """Proxy only: the final Appendix A row is *not* a known loss cone."""
    return np.arcsin((b - 1) / (top - 1))


def predict(
    left: OstErbShell, right: OstErbShell, targets: np.ndarray, *, angular: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows returned in input order for the selected targets; no extrapolation."""
    x = np.asarray(targets, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite (L, B/B0) pairs.")
    if not left.l_shell < right.l_shell:
        raise ValueError("L must increase.")
    corners = (left, right)
    axes = [np.asarray(s.b_over_b0) for s in corners]
    if any(len(axis) < 2 or axis[0] != 1 for axis in axes):
        raise ValueError("Expected two non-degenerate runs starting at B/B0=1.")
    ls = np.asarray([s.l_shell for s in corners])
    tops = np.asarray([a[-1] for a in axes])
    l_shell, b = x.T
    valid = (ls[0] <= l_shell) & (l_shell <= ls[1]) & (b >= 1)
    if angular:
        # B0 = constant/L^3. Interpolate the absolute endpoint, not its ratio.
        top = np.zeros(len(x))
        top[valid] = np.interp(l_shell[valid], ls, tops / ls**3) * l_shell[valid]**3
        for anchor, end in zip(ls, tops, strict=True):
            top[l_shell == anchor] = end
        axes = [_angle(a, a[-1]) for a in axes]
    else:
        top = np.interp(l_shell, ls, tops)
    valid &= (top > 1) & (b <= top)
    y = _angle(b[valid], top[valid]) if angular else b[valid]
    points = np.vstack([np.column_stack((np.full(len(a), h), a))
                        for h, a in zip(ls, axes, strict=True)])
    tri = Delaunay(points)
    q = np.column_stack((l_shell[valid], y))
    indices = tri.find_simplex(q)
    if (indices < 0).any():
        raise ArithmeticError("An in-domain point fell outside the triangulation.")
    transform = tri.transform[indices]
    w = np.einsum("ijk,ik->ij", transform[:, :2], q - transform[:, 2])
    weights = np.column_stack((w, 1 - w.sum(axis=1)))
    if not np.isfinite(weights).all() or (weights < -1e-11).any():
        raise ArithmeticError("Invalid barycentric weights.")
    # A vertex on the other side of a shared edge must not select the
    # fallback if it carries zero weight. Allow for roundoff on that edge.
    weights[np.abs(weights) < 1e-13] = 0
    weights = np.maximum(weights, 0)
    weights /= weights.sum(axis=1, keepdims=True)
    values = np.vstack((left.flux, right.flux))[tri.simplices[indices]]
    linear = np.einsum("ij,ijk->ik", weights, values)
    log_ok = ((values > 0) | (weights[:, :, None] == 0)).all(axis=1)
    logs = np.log(np.where(values > 0, values, 1.0))
    geometric = np.exp(np.einsum("ij,ijk->ik", weights, logs))
    return valid, linear, np.where(log_ok, geometric, linear)


def score(reference: np.ndarray, estimate: np.ndarray) -> dict:
    """Keep false positives; never assign an error percentage to 0/0."""
    if reference.shape != estimate.shape or reference.ndim != 2:
        raise ValueError("Expected paired row-by-energy arrays.")
    if not all(np.isfinite(a).all() and (a >= 0).all() for a in (reference, estimate)):
        raise ValueError("Expected finite nonnegative fluxes.")
    mass = reference.sum(axis=0)
    distance = np.abs(estimate - reference).sum(axis=0)
    return {
        "rows": len(reference),
        "false_positives": int(((estimate > 0) & (reference == 0)).sum()),
        "missed_positives": int(((estimate == 0) & (reference > 0)).sum()),
        "l1_pct_by_energy": [float(100 * d / m) if m else None
                             for d, m in zip(distance, mass, strict=True)],
    }


def challenge(table: OstErbFluxTable) -> dict:
    """Remove an entire shell, including its endpoint, before constructing the mesh."""
    shells = table.shells
    if len(shells) < 4:
        raise ValueError("Need three remaining shells after removal.")
    truth = []
    held_l: list[float] = []
    predictions: dict[str, list[np.ndarray]] = {"raw": [], "angular": []}
    held_out = 0
    for i, current in enumerate(shells[1:-1], 1):
        reduced = replace(table, shells=shells[:i] + shells[i + 1:])
        held_out += len(current.flux)
        gap = [j for j, b in enumerate(current.b_over_b0)
               if not reduced.bounded_shell_indices(l_shell=current.l_shell, b_over_b0=b)]
        if not gap:
            continue
        target = np.array([(current.l_shell, current.b_over_b0[j]) for j in gap])
        truth.append(np.array(current.flux)[gap])
        held_l.extend([current.l_shell] * len(gap))
        for method, blocks in predictions.items():
            support, linear, hybrid = predict(
                shells[i - 1], shells[i + 1], target, angular=method == "angular",
            )
            block = np.full((len(target), 2, len(table.energies_mev)), np.nan)
            block[support, 0] = linear
            block[support, 1] = hybrid
            blocks.append(block)
    n = len(table.energies_mev)
    observed = np.vstack(truth) if truth else np.empty((0, n))
    values = {k: np.vstack(v) if v else np.empty((0, 2, n)) for k, v in predictions.items()}
    supports = {k: np.isfinite(v[:, 0, 0]) for k, v in values.items()}
    common = supports["raw"] & supports["angular"]
    paired_l = np.asarray(held_l)[common]
    paired = {}
    for key, block in values.items():
        for i, rule in enumerate(("linear", "log_else_linear")):
            ref, est = observed[common], block[common, i]
            row = score(ref, est)
            # A large discrepancy on a single shell can dominate the L1 ratio.
            levels = np.unique(paired_l)
            errors = np.abs(ref - est)
            by_l = np.array([errors[paired_l == level].sum(axis=0) for level in levels]).reshape(-1, n)
            row["largest_error_shell_by_energy"] = [
                {"l": float(levels[col.argmax()]), "share_pct": float(100 * col.max() / col.sum())}
                if col.any() else None
                for col in by_l.T
            ]
            paired[key + "_" + rule] = row
    return {
        "energies_mev": table.energies_mev,
        "endpoint_nonzero_cells": sum(v > 0 for s in shells for v in s.flux[-1]),
        "held_out_rows": held_out,
        "unsupported_after_removal": len(observed),
        "covered_by_candidate": {k: int(mask.sum()) for k, mask in supports.items()},
        "unpaired_rows_with_positive_flux": int(np.any(observed[~common] > 0, axis=1).sum()),
        "paired": paired,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    tables = load_ost_erb_appendix_a_tables()
    write_new_json_report(args.output, {
        "schema": "radar.stage4.erb_edge_holdout.v1",
        "status": "INCOMPLETE", "normative_export_allowed": False,
        "scope": "Withheld Appendix A nodes; not an orbit or a physical accuracy estimate.",
        "metric": "100 sum(abs(prediction - flux)) / sum(flux) per energy on common gaps; "
                  "null when the denominator is zero.",
        "tables": {t.name: challenge(t) for t in tables.tables},
    })


if __name__ == "__main__":
    main()
