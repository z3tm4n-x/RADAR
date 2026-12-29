"""Cross-grid diagnostics: compare densities and integrals without extending either axis."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Curve:
    axis: np.ndarray
    y: np.ndarray
    binned: bool
    missing: np.ndarray

    @classmethod
    def read(cls, row, scale=1.0):
        x = np.asarray(row["x"], dtype=float)
        y = np.asarray(row["y"], dtype=float) * scale
        binned = bool(row.get("edges"))
        axis = np.asarray(row["edges"], dtype=float) if binned else x
        if not (x.ndim == y.ndim == axis.ndim == 1 and len(axis) >= 2
                and len(x) == len(y) == len(axis) - int(binned)
                and np.isfinite(axis).all() and np.isfinite(y).all()
                and np.all(y >= 0) and np.all(np.diff(axis) > 0) and axis[0] >= 0):
            raise ValueError("Invalid spectral support or density")
        if binned and not np.all((axis[:-1] <= x) & (x <= axis[1:])):
            raise ValueError("Bin centre outside its channel")
        missing = np.zeros(len(axis) - 1, dtype=bool)
        for i in row.get("unavailable", []):
            if not binned or not 0 <= i < len(missing):
                raise ValueError("Invalid missing channel")
            missing[i] = True
        return cls(axis, y, binned, missing)

    def evaluate(self, x, i, power):
        if self.binned:
            return self.y[i]
        a, b = self.axis[i], self.axis[i + 1]
        u, v = self.y[i], self.y[i + 1]
        t = (x - a) / (b - a)
        result = (1 - t) * u + t * v
        if power:
            ok = (a > 0) & (u > 0) & (v > 0)
            f = np.log1p((x[ok] - a[ok]) / a[ok]) / np.log1p((b[ok] - a[ok]) / a[ok])
            result[ok] = np.exp((1 - f) * np.log(u[ok]) + f * np.log(v[ok]))
        return result

    def areas(self, grid, power=True):
        """Integrate each segment between adjacent knots on a common refinement."""
        if grid[0] < self.axis[0] or grid[-1] > self.axis[-1]:
            raise ValueError("Extrapolation forbidden")
        a, b = grid[:-1], grid[1:]
        i = np.searchsorted(self.axis, a, side="right") - 1
        if np.any(b > self.axis[i + 1]):
            raise ValueError("Grid skips a native knot")
        u, v = self.evaluate(a, i, power), self.evaluate(b, i, power)
        area = (b - a) * (u + v) / 2
        if power and not self.binned:
            # Logarithmic mean of x*y, including the continuous 1/x limit.
            mask = (self.axis[i] > 0) & (self.y[i] > 0) & (self.y[i + 1] > 0)
            left, right = (a * u)[mask], (b * v)[mask]
            dl = np.log(right) - np.log(left)
            mean = np.divide(right - left, dl, out=(right + left) / 2, where=np.abs(dl) > 1e-7)
            area[mask] = mean * np.log1p((b[mask] - a[mask]) / a[mask])
        return area, self.missing[i]


def ratio(a, b):
    return float(a / b) if b > 0 else None


def compare(model, ref, thresholds):
    """Integrals over exactly the common support. No ratio across a missing bin."""
    lo, hi = max(model.axis[0], ref.axis[0]), min(model.axis[-1], ref.axis[-1])
    if not lo < hi:
        return None
    cuts = [t for t in thresholds if lo <= t < hi]
    union = np.unique(np.concatenate((model.axis, ref.axis, cuts)))
    grid = union[(union >= lo) & (union <= hi)]
    a, missing_a = model.areas(grid)
    b, missing_b = ref.areas(grid)
    al, _ = model.areas(grid, False)
    bl, _ = ref.areas(grid, False)
    missing = missing_a | missing_b
    bands = []
    for threshold in [None, *cuts]:
        keep = grid[:-1] >= (lo if threshold is None else threshold)
        valid = keep & ~missing
        gaps = bool((keep & missing).any())
        ma, rb = a[valid].sum(), b[valid].sum()
        bands.append(dict(
            threshold=threshold, lo=lo if threshold is None else threshold, hi=hi,
            gaps=gaps, radar=ma, reference=rb, ratio=None if gaps else ratio(ma, rb),
            linear_ratio=None if gaps else ratio(al[valid].sum(), bl[valid].sum()),
            l1_area=None if gaps else ratio(np.abs(a[valid] - b[valid]).sum(), rb),
        ))
    # For bin averages report a density averaged over the same clipped channel.
    # For point spectra use the printed abscissae, including isolated zeros.
    if model.binned or ref.binned:
        axis = model.axis if model.binned else ref.axis
        ends = np.r_[lo, axis[(axis > lo) & (axis < hi)], hi]
        start = np.searchsorted(grid, ends[:-1])
        valid = ~np.logical_or.reduceat(missing, start)
        left, right = ends[:-1][valid], ends[1:][valid]
        x = (left + right) / 2
        y = np.add.reduceat(a, start)[valid] / (right - left)
        z = np.add.reduceat(b, start)[valid] / (right - left)
    else:
        mask = (ref.axis >= lo) & (ref.axis <= hi)
        left = right = x = ref.axis[mask]
        i = np.minimum(len(model.axis) - 2, np.searchsorted(model.axis, x, side="right") - 1)
        y, z = model.evaluate(x, i, True), ref.y[mask]
    positive = (y > 0) & (z > 0)
    rel = np.abs(y[positive] / z[positive] - 1)
    stats = dict(
        n=len(x), positive=int(positive.sum()), both_zero=int(((y == 0) & (z == 0)).sum()),
        radar_zero=int(((y == 0) & (z > 0)).sum()), ref_zero=int(((z == 0) & (y > 0)).sum()),
        median_abs_rel=float(np.median(rel)) if len(rel) else None,
        max_abs_rel=float(rel.max()) if len(rel) else None,
    )
    return stats, bands, zip(left, right, y, z, strict=True)
