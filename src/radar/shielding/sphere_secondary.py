"""One-collision response at the centre of a homogeneous aluminium sphere.

The radial line of sight is the *outgoing* proton's path. Backtrack the
incoming ray to the outer surface. Use the reaction energy as the variable,
so the CM-to-LAB boost does not depend implicitly on the unknown entrance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.resources import as_file, files
from itertools import groupby
import json
from math import isfinite, sqrt
from typing import Iterator

import numpy as np
from numpy.typing import NDArray

from radar.core.project import CalculationConfig
from radar.data.integrity import validate_normative_resource_integrity
from radar.nuclear.kalbach import KalbachMann, PROTON_AL27_DRIFT
from radar.nuclear.tendl import parse_mf6_secondary_proton_points
from radar.shielding import proton_al_secondary as inner
from radar.shielding.mission_gl4 import MissionGL4, RESOURCES, _Response
from radar.shielding.mission_grids import Grid, depth_windows, proton_windows
from radar.shielding.mission_local import _axes
from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_al_survival import (
    AVOGADRO_CONSTANT_MOL_INV,
    AL27_MOLAR_MASS_G_MOL,
    BARN_CM2,
)
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)

Array = NDArray[np.float64]
ENDF = "tendl/p-Al027.tendl.txt"
VERSION = "radar.gl4.solid_sphere.classical.v1"
KEYS = ("sep2", "gcr2", "ap8", "ap9")


def incoming_path(radius: float, remaining: float, mu_lab: float) -> float:
    """Lengths in g/cm². Mu=1 means forward emission towards the detector."""
    if not (isfinite(radius) and 0 <= remaining <= radius and -1 <= mu_lab <= 1):
        raise ValueError("Invalid sphere radius, remaining depth or LAB cosine.")
    x = remaining * mu_lab
    gap = (radius - remaining) * (radius + remaining)
    root = sqrt(gap + x * x)
    return gap / (root + x) if x > 0 else root - x


@dataclass(frozen=True)
class Orders:
    reaction: int = 4
    emission: int = 2
    angle: int = 12
    radius: int = 8

    def __post_init__(self) -> None:
        for n in (self.reaction, self.emission, self.angle, self.radius):
            if type(n) is not int or not 1 <= n <= 64:
                raise ValueError("Invalid sphere quadrature order.")


def _angular(
    kernel: inner.SecondaryProtonKernel,
) -> dict[tuple[int, int, float], tuple[KalbachMann, ...]]:
    validate_normative_resource_integrity(ENDF)
    with as_file(files("radar.data.normative").joinpath(ENDF)) as path:
        _, points = parse_mf6_secondary_proton_points(path)
    groups = {
        k: tuple(g)
        for k, g in groupby(points, key=lambda p: (p.mt, p.product_index, p.incident_energy_mev))
    }
    angular = {}
    for product in kernel.products:
        for e, xs, ys in zip(
            product.pdf_incident_energy_mev,
            product.emitted_energy_mev_by_incident,
            product.pdf_per_mev_by_incident,
            strict=True,
        ):
            key = product.mt, product.product_index, e
            pts = groups.pop(key, ())
            if (
                len(pts) != len(xs)
                or not np.allclose([p.emitted_energy_mev for p in pts], xs, rtol=1e-13, atol=0)
                or not np.allclose([p.pdf_per_mev for p in pts], ys, rtol=1e-13, atol=0)
            ):
                raise ValueError(f"TENDL angular/energy mismatch at {key}.")
            angular[key] = tuple(KalbachMann.from_proton_al27(p) for p in pts)
    if groups or len(angular) != 106:
        raise ValueError("Incomplete MF6 angular coverage.")
    return angular


def _births(
    stop: ProtonAlRangeEnergyTable, kernel: inner.SecondaryProtonKernel, orders: Orders
) -> Iterator[tuple[Array, Array, Array, Array]]:
    # Linearly mix the two endpoint distributions, not the two slopes. Each
    # LEP=1 interval carries its left probability density and angular law.
    angular = _angular(kernel)
    mu, wm = np.polynomial.legendre.leggauss(orders.angle)
    x, w = np.polynomial.legendre.leggauss(orders.emission)
    panels = {}
    for p in kernel.products:
        for i, ein in enumerate(p.pdf_incident_energy_mev):
            pdf = np.asarray(p.pdf_per_mev_by_incident[i][:-1])
            keep = pdf > 0
            edges = np.asarray(p.emitted_energy_mev_by_incident[i])
            h = np.diff(edges)[keep] * 0.5
            cm = edges[:-1][keep, None] + h[:, None] * (1 + x)
            laws = angular[p.mt, p.product_index, ein][:-1]
            f = np.array([[law.density(float(u)) for u in mu] for law in laws])[keep]
            mass = (pdf[keep] * h)[:, None, None] * w[None, :, None] * (f * wm)[:, None, :]
            panels[p.mt, p.product_index, i] = np.sqrt(cm[:, :, None]), mass
    nodes, weights = np.polynomial.legendre.leggauss(orders.reaction)
    knots = [
        e
        for e in inner._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop)
        if e <= 200.0
    ]
    for lo, hi in zip(knots, knots[1:]):
        half = 0.5 * (hi - lo)
        for node, weight in zip(nodes, weights, strict=True):
            reaction = float(lo + half * (1 + node))
            drift = sqrt(reaction) * PROTON_AL27_DRIFT
            active = inner._active_secondary_products_at_incident_energy(
                kernel=kernel, incident_energy_mev=reaction
            )
            for term in active:
                prod = term.distribution
                for index, mix in term.pdf_components:
                    v, prob = panels[prod.mt, prod.product_index, index]
                    longitudinal = drift + v * mu
                    lab = longitudinal**2 + (v * v) * ((1 - mu) * (1 + mu))
                    valid = lab >= stop.energy_mev[0]
                    if not valid.any():
                        continue
                    e = lab[valid]
                    if np.max(e) > 200.0:
                        raise ValueError("Secondary birth exceeds MT3 support.")
                    cosine = np.clip(longitudinal[valid] / np.sqrt(e), -1.0, 1.0)
                    yield (
                        np.full_like(e, reaction),
                        e,
                        cosine,
                        prob[valid] * (mix * half * weight * term.coefficient_per_g_cm2),
                    )


def _batches(samples: Iterator[tuple[Array, Array, Array, Array]]) -> Iterator[tuple[Array, ...]]:
    parts = []
    size = 0
    for part in samples:
        parts.append(part)
        size += len(part[0])
        if size >= 32768:
            yield tuple(np.concatenate(a) for a in zip(*parts, strict=True))
            parts = []
            size = 0
    if parts:
        yield tuple(np.concatenate(a) for a in zip(*parts, strict=True))


class _Optical:
    """Same integral of piecewise-linear sigma/stopping as the direct kernel."""

    def __init__(self, stop: ProtonAlRangeEnergyTable, kernel: inner.SecondaryProtonKernel):
        if kernel.nonelastic_cross_section is None:
            raise ValueError("Missing MT3.")
        tab = inner._build_nonelastic_optical_depth_table(
            stopping_table=stop, cross_section_table=kernel.nonelastic_cross_section
        )
        self.x = np.asarray(tab.energy_mev)
        self.base = np.asarray(tab.cumulative_optical_depth)
        self.s = np.asarray(tab.sigma_left_barn)
        self.t = np.asarray(tab.stopping_left_mev_cm2_g)
        width = np.diff(self.x)
        self.ds = (np.asarray(tab.sigma_right_barn) - self.s) / width
        self.dt = (np.asarray(tab.stopping_right_mev_cm2_g) - self.t) / width

    def __call__(self, values: Array) -> Array:
        if np.any((values < self.x[0]) | (values > self.x[-1])):
            raise ValueError("Optical depth outside TENDL support.")
        i = np.minimum(np.searchsorted(self.x, values, side="right") - 1, len(self.x) - 2)
        h = values - self.x[i]
        t = self.t[i]
        z = h * self.dt[i] / t
        # integral_0^1 u/(1+zu) du, stable near a flat denominator.
        small = abs(z) < 1.0e-4
        m = (z - np.log1p(z)) / np.where(small, 1.0, z * z)
        m = np.where(small, 0.5 - z / 3 + z * z / 4 - z**3 / 5, m)
        integral = h / t * (self.s[i] + (self.ds[i] * h - self.s[i] * z) * m)
        return np.asarray(
            self.base[i] + (AVOGADRO_CONSTANT_MOL_INV * BARN_CM2 / AL27_MOLAR_MASS_G_MOL) * integral,
            dtype=np.float64,
        )


def _rays(
    d: float, orders: Orders, stop: ProtonAlRangeEnergyTable, kernel: inner.SecondaryProtonKernel
) -> Iterator[tuple[Array, Array, Array]]:
    """Entrance energy, residual range and weight for each ray reaching the centre."""
    opt = _Optical(stop, kernel)
    grid = np.asarray(stop.energy_mev)
    ranges = np.asarray(stop.range_g_cm2)
    slope = np.diff(ranges) / np.diff(grid)
    nodes, weights = np.polynomial.legendre.leggauss(orders.radius)
    for e, b, mu, weight in _batches(_births(stop, kernel, orders)):
        rb = np.interp(b, grid, ranges)
        re = np.interp(e, grid, ranges)
        half = np.minimum(d, rb - ranges[0]) * 0.5
        common = weight * half * slope[np.searchsorted(grid, e) - 1]
        tau0 = opt(e)
        tau1 = opt(b)
        for node, w in zip(nodes, weights, strict=True):
            r = half * (1 + node)
            z = r * mu
            gap = (d - r) * (d + r)
            root = np.sqrt(gap + z * z)
            length = np.where(z > 0, gap / (root + abs(z)), root - z)
            origin = re + length
            if np.max(origin) > ranges[-1]:
                raise ValueError("Primary ray exceeds CATIMA range.")
            j = np.searchsorted(ranges, origin) - 1
            entry = grid[j] + (origin - ranges[j]) / slope[j]
            residual = np.maximum(rb - r, ranges[0])
            exit_e = np.interp(residual, ranges, grid)
            # M4: unity only for the incoming path if it crosses 200 MeV.
            # The outgoing path still receives the full evaluated correction.
            loss_in = np.where(entry <= 200.0, opt(np.minimum(entry, 200.0)) - tau0, 0.0)
            loss_out = tau1 - opt(exit_e)
            survival = np.exp(-np.maximum(loss_in, 0.0) - np.maximum(loss_out, 0.0))
            # dE_entry/dE_reaction at fixed path. Transform CM angle only
            # after fixing reaction energy (triangular change of variables).
            yield entry, residual, common * w * survival / slope[j]


def _matrix(
    axes: dict[str, Grid],
    windows: dict[str, Grid],
    d: float,
    orders: Orders,
    stop: ProtonAlRangeEnergyTable,
    kernel: inner.SecondaryProtonKernel,
) -> tuple[Array, Array, Array]:
    # First two moments in each interval suffice for every linear source
    # and each native AP8 bin. Exit projection conserves counts, not densities.
    source = np.unique([0.0, 200.0, *(v for k in KEYS for v in axes[k])])
    edges = np.unique([0.0, 150.0, *(v for grid in windows.values() for v in grid)])
    split = np.interp(edges, stop.energy_mev, stop.range_g_cm2)
    cols = len(edges) - 1
    data = np.zeros((2, len(source) - 1, cols))
    for entry, residual, mass in _rays(d, orders, stop, kernel):
        i = np.searchsorted(source, entry, side="right") - 1
        j = np.searchsorted(split, residual, side="right") - 1
        if np.any((i < 0) | (i >= len(source) - 1) | (j < 0) | (j >= cols)):
            raise ValueError("Ray outside integration matrix.")
        f = (entry - source[i]) / (source[i + 1] - source[i])
        flat = i * cols + j
        for row, part in zip(data, (mass * (1 - f), mass * f), strict=True):
            row += np.bincount(flat, weights=part, minlength=row.size).reshape(row.shape)
    return source, edges, data


def _project(
    key: str,
    axis: Grid,
    window: Grid,
    source: Array,
    edges: Array,
    data: Array,
    d: float,
    stop: ProtonAlRangeEnergyTable,
) -> _Response:
    bins = key == "ap8"
    x = np.asarray(axis)
    i = np.searchsorted(source, x)
    size = len(x) - int(bins)
    response = np.zeros((size, len(edges) - 1))
    missing = np.zeros(size, dtype=bool)
    outside = np.zeros(size)
    # No reaction within support is possible even along a full diameter.
    limit = stop.energy_at_range(min(stop.max_range_g_cm2, stop.range_at_energy(200.0) + 2 * d))
    for j, (lo, hi) in enumerate(zip(i, i[1:])):
        width = x[j + 1] - x[j]
        points = source[lo : hi + 1]
        m = data[:, lo:hi, :]
        omitted = max(0.0, x[j + 1] - max(x[j], limit))
        if bins:
            response[j] = m.sum(axis=(0, 1))
            missing[j] = np.any(m[:, points[:-1] >= 200, :] > 0)
            outside[j] = omitted
        else:
            t = (points - x[j]) / width
            right = np.stack((t[:-1], t[1:]))
            for off, factor in enumerate((1.0 - right, right)):
                block = m * factor[:, :, None]
                response[j + off] += block.sum(axis=(0, 1))
                missing[j + off] |= np.any(block[:, points[:-1] >= 200, :] > 0)
            outside[j] += omitted**2 / (2 * width)
            outside[j + 1] += omitted - omitted**2 / (2 * width)
    cuts = np.searchsorted(edges, window)
    counts = np.column_stack([response[:, a:b].sum(axis=1) for a, b in zip(cuts, cuts[1:])])
    below = response[:, : cuts[0]].sum(axis=1)
    if np.any(response[:, cuts[-1] :]):
        raise ValueError("Nonzero secondary above the declared window.")
    cut = response[:, np.searchsorted(edges, 150.0) : cuts[-1]].sum(axis=1)
    return replace(
        _Response.parse(
            dict(
                counts=counts,
                below=below,
                cut150=cut,
                outside=outside,
                missing_mt3=missing.tolist(),
            ),
            size,
            len(cuts) - 1,
        ),
        depth_budget_exceeded=False,
    )


def build_sphere_depth(
    axes: dict[str, Grid], windows: dict[str, Grid], d: float, orders: Orders
) -> dict[tuple[str, float], _Response]:
    if not isfinite(d) or d <= 0:
        raise ValueError("A positive aluminium thickness is required.")
    stop = load_normative_proton_al_range_table()
    windows = depth_windows(windows, stop, d)
    kernel = load_normative_secondary_proton_kernel()
    source, edges, data = _matrix(axes, windows, d, orders, stop, kernel)
    return {
        (key, d): _project(key, axes[key], windows[key[:3]], source, edges, data, d, stop)
        for key in KEYS
    }


@dataclass(frozen=True)
class SphereMissionGL4(MissionGL4):
    """Opt-in diagnostic. Build once per depth for all three mission sources."""

    depths: tuple[float, ...]
    orders: Orders

    @classmethod
    def for_config(cls, config: CalculationConfig) -> SphereMissionGL4:
        if not config.mission_grid_v3:
            raise ValueError("Для сферического отклика нужна сетка миссии v3.")
        axes = _axes(config)
        windows = proton_windows(full_protons=True)
        depths = tuple(float(d) for d in config.shielding.thicknesses_g_cm2)
        orders = Orders()
        resources = {
            name: validate_normative_resource_integrity(name).sha256 for name in (*RESOURCES, ENDF)
        }
        recipe = dict(
            version=VERSION,
            inputs=axes,
            outputs=windows,
            depths=depths,
            orders=vars(orders),
            resources=resources,
        )
        digest = sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return cls(digest, axes, windows, {}, depths, orders)

    def has_depth(self, d: float) -> bool:
        return d in self.depths

    def _response(self, key: str, d: float) -> _Response:
        if key not in KEYS or not self.has_depth(d) or d <= 0:
            raise ValueError("No matching spherical response.")
        if (key, d) not in self.kernels:
            self.kernels.update(build_sphere_depth(self.inputs, self.outputs, d, self.orders))
        return self.kernels[key, d]

    def _sphere_trace(self) -> tuple[tuple[str, str], ...]:
        return (
            ("incident_quadrature", f"reaction_energy_gl{self.orders.reaction}"),
            ("depth_steps", str(self.orders.radius)),
            ("emission_energy_order", str(self.orders.emission)),
            ("cm_cosine_order", str(self.orders.angle)),
            ("mt3_policy", "incoming_path_or_unity_outgoing_evaluated"),
            ("mf6_cm_to_lab_transform", "classical_p_al27_awi_awr"),
            ("secondary_angular_transport", "kalbach_mann_solid_sphere_centre"),
            ("sphere_operator", VERSION),
        )
