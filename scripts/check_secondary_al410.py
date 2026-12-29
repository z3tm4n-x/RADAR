"""4.10.2: reverse the GL4 integration order for secondary protons.

At fixed production depth first fold the *whole incident spectrum* into the
106 MF6 endpoint distributions. Only then transport emitted protons through
the remaining Al. Shares the data and the collinear one-generation model,
not the production response matrix, GL4 quadrature or its depth partition.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import roots_legendre

from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts.compare_spectra410 import store_csv
from scripts.stage410_plan import AL_DEPTHS, ORBITS

TARGET = 6.02214076e23 * 1e-24 / 26.9815385  # nuclei per g times cm² per barn
SOURCES = ("sep", "gcr", "ap8", "ap9")


def sigma(table, e):
    """Keep both MF3 limits without passing duplicate abscissae to interp."""
    x, y = list(table.energy_mev), list(table.sigma_barn)
    for jump in table.discontinuities:
        i = x.index(jump.energy_mev)
        x.insert(i, np.nextafter(jump.energy_mev, -np.inf))
        y.insert(i, jump.left_sigma_barn)
    return np.interp(e, x, y, left=0, right=0)


class Transfer:
    def __init__(self):
        s = load_normative_proton_al_range_table()
        self.k = load_normative_secondary_proton_kernel()
        if self.k.incident_energy_support.maximum_mev != 200:
            raise ValueError("Unexpected reaction support")
        self.energy, self.ranges = s.energy_mev, s.range_g_cm2
        # Integrate sigma/S numerically rather than using the runtime primitive.
        self.grid = np.linspace(s.energy_mev[0], 200, 200001)
        stop = np.interp(self.grid, self.energy, s.stopping_mev_cm2_g)
        tau = TARGET * sigma(self.k.nonelastic_cross_section, self.grid) / stop
        self.tau = cumulative_trapezoid(tau, self.grid, initial=0)
        knots = set(e for e in self.energy if e < 200)
        for p in self.k.products:
            knots.update(self.k.cross_sections_by_mt[p.mt].energy_mev)
            knots.update(p.incident_energy_mev)
            knots.update(p.pdf_incident_energy_mev)
        self.reactions = sorted(knots)
        self.birth = sorted(
            {e for p in self.k.products for g in p.emitted_energy_mev_by_incident for e in g}
        )
        self.pdf = []
        for p in self.k.products:
            for x, y in zip(
                p.emitted_energy_mev_by_incident, p.pdf_per_mev_by_incident, strict=True
            ):
                i = np.searchsorted(x, self.birth, side="right") - 1
                self.pdf.append(np.where((i >= 0) & (i < len(x) - 1), np.asarray(y)[i], 0))
        self.pdf = np.asarray(self.pdf)

    def shift(self, e, dx):
        return np.interp(np.interp(e, self.energy, self.ranges) + dx, self.ranges, self.energy)

    def survival(self, a, b):
        return np.exp(np.interp(b, self.grid, self.tau) - np.interp(a, self.grid, self.tau))

    def incident(self, z, knots, spectra):
        # Integrate in entrance energy with 3 Gauss points on each smooth piece.
        limits = self.shift(self.reactions, z)
        mesh = np.union1d(limits, knots[(knots > limits[0]) & (knots < limits[-1])])
        h = np.diff(mesh)[:, None] / 2
        x = (mesh[:-1, None] + h * (1 + np.array([-np.sqrt(0.6), 0, np.sqrt(0.6)]))).ravel()
        e = self.shift(x, -z)
        w = (h * np.array([5, 8, 5]) / 9).ravel() * TARGET
        w *= np.where(x > 200, 1, self.survival(x, e))
        # Mix endpoint PDFs using reaction energy, not the energy at entry.
        transform = np.zeros((len(x), len(self.pdf)))
        start = 0
        for p in self.k.products:
            q = p.pdf_incident_energy_mev
            y = np.interp(e, p.incident_energy_mev, p.yield_value, left=0, right=0)
            a = w * sigma(self.k.cross_sections_by_mt[p.mt], e) * y
            i = np.flatnonzero((a > 0) & (e >= q[0]) & (e <= q[-1]))
            j = np.searchsorted(q, e[i]).clip(1, len(q) - 1)
            t = np.interp(e[i], q, np.arange(len(q))) - (j - 1)
            transform[i, start + j - 1] = (1 - t) * a[i]
            transform[i, start + j] = t * a[i]
            start += len(q)
        f = []
        for g, values, binned in spectra:
            if binned:
                i = np.searchsorted(g, x, side="right")
                f.extend(np.pad(values, ((0, 0), (1, 1)))[:, i])
            else:
                f.extend(np.interp(x, g, row, left=0, right=0) for row in values)
        return np.vstack(f) @ transform

    def exit(self, r, edges):
        # Each emission histogram is constant between two adjacent birth edges.
        x = self.shift(edges, r)
        if np.any(np.diff(x) <= 0):
            raise ValueError("Unresolved birth-energy interval")
        nodes = np.union1d(x, [v for v in self.birth if x[0] < v < x[-1]])
        mid = (nodes[1:] + nodes[:-1]) / 2
        cell = np.searchsorted(self.birth, nodes[:-1], side="right") - 1
        survive = self.survival(mid, self.shift(mid, -r))
        # Original common output mesh applies the MT3 policy per complete bin.
        upper = np.searchsorted(x, nodes[1:])
        w = np.diff(nodes) * np.where(x[upper] > 200, 1, survive)
        pieces = self.pdf[:, cell] * w
        return np.add.reduceat(pieces, np.searchsorted(nodes, x[:-1]), axis=1)

    def solve(self, d, spectra, grids, order):
        # Keep all native edges through the highest possible birth energy.
        edges = np.unique(np.concatenate([*grids, [150.0]]))
        edges = edges[: np.searchsorted(edges, self.birth[-1], side="right") + 1]
        knots = np.unique(np.concatenate([g for g, _, _ in spectra] + [self.energy, [200.0]]))
        n = len(spectra[0][1])
        area = np.zeros((n * len(spectra), len(edges) - 1))
        # Quadratic mapping resolves low residual ranges close to the detector.
        t, w = roots_legendre(order)
        for u, weight in zip((t + 1) / 2, w, strict=True):
            r = d * u * u
            area += (d * u * weight) * (self.incident(d - r, knots, spectra) @ self.exit(r, edges))
        for g, block in zip(grids, np.split(area, len(spectra)), strict=True):
            out = np.zeros((n, len(g) - 1))
            i = np.searchsorted(edges, g).clip(max=len(edges) - 1)
            for j, (start, end) in enumerate(zip(i, i[1:])):
                out[:, j] = block[:, start:end].sum(axis=1)
            yield out


def evaluate(transfer, rows, d, order):
    spectra, grids, reference, totals = [], [], [], []
    for name in SOURCES:
        records = [values[name] for _, _, values in rows]
        layers = [next(a for a in rec["layers"] if a["depth"] == d) for rec in records]
        if any(
            (v["x"], v["edges"], s["edges"])
            != (records[0]["x"], records[0]["edges"], layers[0]["edges"])
            for v, s in zip(records, layers, strict=True)
        ):
            raise ValueError(f"{name}: different grids")
        binned = name == "ap8"
        axis = records[0]["edges" if binned else "x"]
        values = np.asarray([v["y"] for v in records])
        edges = np.asarray(layers[0]["edges"])
        bins = np.asarray([v["secondary"] for v in layers]) * np.diff(edges)
        totals.append(np.asarray([v["total"] for v in layers]) @ np.diff(edges))
        if (
            len(axis) != values.shape[1] + int(binned)
            or not np.all(np.diff(axis) > 0)
            or not np.all(np.diff(edges) > 0)
        ):
            raise ValueError("Invalid input or output grid")
        if any(not np.isfinite(a).all() or np.any(a < 0) for a in (bins, values)):
            raise ValueError("Invalid spectra")
        spectra.append((axis, values, binned))
        grids.append(edges)
        reference.append(bins)
    for name, edges, base, total, control in zip(
        SOURCES, grids, reference, totals, transfer.solve(d, spectra, grids, order), strict=True
    ):
        # Whole channels only: common new sub-band below the old CATIMA limit.
        low = edges[1:] <= 0.09
        if edges[0] != 0.01 or not low.any():
            raise ValueError(f"{name}: 10 keV secondary channels missing")
        for (orbit, mode, _), a, b, full in zip(rows, base, control, total, strict=True):
            if np.any(b < 0) or not np.isfinite(b).all() or bool(a.sum()) != bool(b.sum()):
                raise ValueError(
                    f"{orbit} {name} {d}: secondary integral mismatch or invalid control"
                )
            delta = abs(a - b)
            yield dict(
                orbit=orbit,
                mode=mode,
                source=name,
                depth=d,
                order=order,
                count=len(a),
                runtime=a.sum(),
                control=b.sum(),
                low_upper_mev=edges[1:][low][-1],
                low_runtime=a[low].sum(),
                low_control=b[low].sum(),
                relative=a.sum() / b.sum() - 1 if b.sum() else None,
                absolute_sum=delta.sum() / b.sum() if b.sum() else None,
                relative_to_total=(a.sum() - b.sum()) / full if full else None,
                positive_pairs=int(np.sum((a > 0) & (b > 0))),
                both_zero=int(np.sum((a == 0) & (b == 0))),
                one_zero=int(np.sum((a == 0) != (b == 0))),
                zero_share=delta[(a == 0) != (b == 0)].sum() / b.sum() if b.sum() else None,
                worst_share=delta.max() / b.sum() if b.sum() else None,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--order", type=int, default=512)
    args = cli.parse_args()
    rows = []
    for orbit in ORBITS:
        result = json.loads((args.raw / f"{orbit}.json").read_bytes())
        rows.extend((orbit, mode, result[mode]) for mode in ("peak", "cumulative"))
    transfer = Transfer()
    report = []
    for depth in AL_DEPTHS:
        batch = list(evaluate(transfer, rows, depth, args.order))
        print(
            depth,
            len(batch),
            max(abs(r["relative"] or 0) for r in batch),
            max((r["absolute_sum"] or 0) for r in batch),
            flush=True,
        )
        report.extend(batch)
    store_csv(args.output, report)
