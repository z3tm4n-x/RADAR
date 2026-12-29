"""Source-linear GL4 response for the current mission, without saved spectra.

The common panels include both refinement levels and both belt axes, as in
the verified 4.5 partition. Only the level-2 basis functions are stored.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import fsum, isclose
import os

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from radar.core.project import CalculationConfig
from radar.data.integrity import validate_normative_resource_integrity
from radar.local_cache import cache_directory, entry
from radar.erb.irene import AP9_MEV
from radar.erb.mcilwain import _PROTON_EDGES
from radar.gcr.cutoff_grid import CutoffGrid
from radar.gcr.event_grid import build_ost_event_grid_plan
from radar.shielding import proton_al_secondary as inner
from radar.shielding.mission_gl4 import MissionGL4, RESOURCES, _Response
from radar.shielding.mission_grids import Grid, depth_windows, mission_grids, proton_windows
from radar.shielding.mission_native import LIB, Responses
from radar.shielding.mission_prepared import PreparedRows, prepared_directory
from radar.shielding.proton_incident_panels import _outside_reaction_support_at_every_depth
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.solar_activity.model import build_calculation_solar_activity

_LOCAL_VERSION = "radar.gl4.local.v1"
_KEYS = ("sep2", "gcr2", "ap8", "ap9")


def _axes(config: CalculationConfig) -> dict[str, Grid]:
    solar = build_calculation_solar_activity(config)
    axes = {"ap8": _PROTON_EDGES, "ap9": AP9_MEV}
    for level in (2, 4):
        grids = mission_grids(level, full_protons=True)
        plan = build_ost_event_grid_plan(
            base_grid=grids.gcr_proton, symbols=("H",), solar_activity=solar,
            cutoff_grid=CutoffGrid(config.orbit, config.kp) if level == 2 else None,
        )
        axes[f"gcr{level}"] = plan.ions[0].energy_grid_mev_per_nucleon
        axes[f"sep{level}"] = grids.sep_proton
    # Keep the common panel partition nested without a second cutoff search.
    axes["gcr4"] = tuple(sorted(set(axes["gcr4"]).union(axes["gcr2"])))
    return axes


# For each nonzero basis function: row, left and right value on this panel.
def _basis(axis: Grid, a: float, b: float, *, binned: bool) -> tuple[tuple[int, float, float], ...]:
    if b <= axis[0] or a >= axis[-1]:
        return ()
    j = bisect_right(axis, a) - 1
    if j < 0 or b > axis[j + 1]:
        raise ValueError("GL4 panel crosses a source boundary.")
    if binned:
        return ((j, 1.0, 1.0),)
    width = axis[j + 1] - axis[j]
    left, right = (a - axis[j]) / width, (b - axis[j]) / width
    return ((j, 1 - left, 1 - right), (j + 1, left, right))


def _build_depth(
    axes: dict[str, Grid], windows: dict[str, Grid], d: float, engine: Responses,
    prepared: PreparedRows | None = None,
) -> dict[tuple[str, float], _Response]:
    stop = load_normative_proton_al_range_table()
    windows = depth_windows(windows, stop, d)
    kernel = load_normative_secondary_proton_kernel()
    support = kernel.incident_energy_support
    if support is None:
        raise ValueError("Missing reaction support.")
    edges = tuple(sorted({e for grid in windows.values() for e in grid} | {150.0}))
    # The fixed-depth operator does not add exit crossings. Distinguish that
    # policy from actual exhaustion of the optional partition's knot budget.
    partition = inner._prepare_exit_depth_partition(
        output_edges_mev=edges, thickness_g_cm2=d, stopping_table=stop, kernel=kernel,
        options=inner.DepthCrossingQuadrature(),
    )
    knots = inner._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop)
    boundaries = inner._point_source_quadrature_boundaries(
        source_nodes=tuple(sorted({e for axis in axes.values() for e in axis})),
        incident_energy_knots=knots, stopping_table=stop, thickness_g_cm2=d,
    )
    # Each GL4 node is evaluated once even when distinct panels round to the
    # same binary64 coordinate. Keep all their weights (including endpoints).
    by_energy: dict[float, list[tuple[int, float]]] = {}
    slices: dict[str, slice] = {}
    rows = 0
    for key in _KEYS:
        count = len(axes[key]) - int(key == "ap8")
        slices[key] = slice(rows, rows + count)
        rows += count
    omitted: list[list[float]] = [[] for _ in range(rows)]
    for a, b in zip(boundaries, boundaries[1:]):
        outside = (
            a < stop.energy_mev[0] or b > stop.energy_mev[-1]
            or _outside_reaction_support_at_every_depth(a, d, stop, support.maximum_mev)
        )
        for key in _KEYS:
            for j, left, right in _basis(axes[key], a, b, binned=key == "ap8"):
                i = slices[key].start + j
                if outside:
                    omitted[i].append((b - a) * (0.5 * left + 0.5 * right))
                    continue
                for node, w in zip(inner._GAUSS_LEGENDRE_4_NODES, inner._GAUSS_LEGENDRE_4_WEIGHTS,
                                   strict=True):
                    t = 0.5 * (1 + node)
                    energy = a + t * (b - a)
                    coeff = 0.5 * w * (b - a) * ((1 - t) * left + t * right)
                    if coeff:
                        by_energy.setdefault(energy, []).append((i, coeff))
    energies = sorted(by_energy)
    entries = [(i, j, v) for j, e in enumerate(energies) for i, v in by_energy[e]]
    op = csr_matrix(
        ([v for i, j, v in entries], ([i for i, j, v in entries], [j for i, j, v in entries])),
        shape=(rows, len(energies)),
    )
    outside_area = np.array([fsum(parts) for parts in omitted])
    areas = np.asarray(op.sum(axis=1)).ravel() + outside_area
    for key in _KEYS:
        axis = axes[key]
        widths = np.diff(axis)
        expected = widths if key == "ap8" else 0.5 * (np.r_[0, widths] + np.r_[widths, 0])
        if not all(isclose(v, w, rel_tol=4e-14)
                   for v, w in zip(areas[slices[key]], expected, strict=True)):
            raise ValueError(f"GL4 basis integral changed for {key}.")

    # Use the complete last bin intersecting the emitted-energy support.
    top = max(g[-1] for p in kernel.products for g in p.emitted_energy_mev_by_incident)
    end = bisect_right(edges, top)
    workers = min(6, os.cpu_count() or 1)
    samples = (engine.compute(energies, d, edges[:end + 1], 1, workers) if prepared is None
               else prepared.compute(engine, energies, d, edges[:end + 1], workers))
    counts = np.zeros((rows, len(edges) - 1))
    counts[:, :end] = op @ samples[:, :-1]
    missing = (op @ samples[:, -1]) > 0
    result = {}
    for key, block in slices.items():
        window = windows[key[:3]]
        ix = [edges.index(x) for x in window]
        native = np.column_stack(
            [counts[block, i:j].sum(axis=1) for i, j in zip(ix, ix[1:])]
        )
        response = _Response.parse(
            dict(
                counts=native,
                missing_mt3=missing[block].tolist(),
                outside=outside_area[block],
                below=counts[block, :ix[0]].sum(axis=1),
                cut150=counts[block, edges.index(150.0):ix[-1]].sum(axis=1),
            ),
            len(native), len(ix) - 1,
        )
        result[key, d] = replace(response, depth_budget_exceeded=partition.budget_exceeded)
    return result


def _encode_depth(kernels: dict[tuple[str, float], _Response], d: float) -> bytes:
    rows = {}
    for key in _KEYS:
        op = kernels[key, d]
        rows[key] = dict(counts=op.counts.tolist(), below=op.below.tolist(),
                         cut150=op.cut150.tolist(), outside=op.outside.tolist(),
                         missing_mt3=op.missing, budget=op.depth_budget_exceeded)
    return json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()


def _decode_depth(data: bytes, axes: dict[str, Grid], windows: dict[str, Grid],
                  d: float) -> dict[tuple[str, float], _Response]:
    windows = depth_windows(windows, load_normative_proton_al_range_table(), d)
    rows = json.loads(data)
    if not isinstance(rows, dict) or set(rows) != set(_KEYS):
        raise ValueError("Incomplete cached GL4 response.")
    result = {}
    for key in _KEYS:
        row = rows[key]
        if not isinstance(row, dict) or type(row.get("budget")) is not bool:
            raise ValueError("Invalid cached GL4 partition.")
        op = _Response.parse(row, len(axes[key]) - int(key == "ap8"), len(windows[key[:3]]) - 1)
        result[key, d] = replace(op, depth_budget_exceeded=row["budget"])
    return result


@dataclass(frozen=True)
class LocalMissionGL4(MissionGL4):
    """Lazy per-run matrices. The fingerprint covers the recipe, not a file."""

    depths: tuple[float, ...]
    engine: Responses
    depth_identity: bytes = b""
    prepared: PreparedRows | None = None

    @classmethod
    def for_config(cls, config: CalculationConfig) -> LocalMissionGL4:
        axes = _axes(config)
        windows = proton_windows(full_protons=True)
        depths = tuple(float(d) for d in config.shielding.thicknesses_g_cm2)
        resources = {name: validate_normative_resource_integrity(name).sha256 for name in RESOURCES}
        if not LIB.is_file():
            raise ValueError("Нет встроенного модуля GL4. Установите сборку RADAR для этой платформы.")
        recipe = dict(
            version=_LOCAL_VERSION, inputs=axes, outputs=windows, depths=depths,
            resources=resources, native=sha256(LIB.read_bytes()).hexdigest(),
        )
        digest = sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()
        # A depth depends on the full incident/exit grids, data and binary,
        # not on the order or presence of other requested shields.
        identity = json.dumps({**recipe, "depths": None}, sort_keys=True, allow_nan=False).encode()
        engine = Responses()
        # A monoenergetic response does not use any incident grid, only the
        # exact entrance energy, native tables, output edges and thickness.
        # Keep the v1 namespace for monoenergetic rows. PreparedRows hashes
        # the actual emitted edges (through the last supported bin) and d;
        # extending an empty high-energy window must not invalidate those rows.
        # Whole matrices above still key on *all* new incident/exit edges.
        spec = dict(recipe, inputs=None, outputs=proton_windows(), depths=None, halves=1)
        row_key = sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode())
        row_key.update(engine.packed_inputs())
        prepared = PreparedRows(prepared_directory(), row_key.digest())
        return cls(digest, axes, windows, {}, depths, engine, identity, prepared)

    def _depth(self, d: float) -> dict[tuple[str, float], _Response]:
        root = cache_directory()
        if root is None or not self.depth_identity:
            return _build_depth(self.inputs, self.outputs, d, self.engine, self.prepared)
        item = entry(root, "gl4-v1", self.depth_identity + float(d).hex().encode())
        data = item.load(16 * 1024**2)
        if data is not None:
            try:
                return _decode_depth(data, self.inputs, self.outputs, d)
            except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
                pass
        fresh = _build_depth(self.inputs, self.outputs, d, self.engine, self.prepared)
        item.store(_encode_depth(fresh, d))
        return fresh

    def prepare_depth(self, d: float) -> tuple[int, int]:
        """Populate only reusable energy rows, bypassing the whole-matrix cache."""
        if self.prepared is None or not self.has_depth(d):
            raise ValueError("No matching local GL4 preparation recipe.")
        store = replace(self.prepared, preparing=True, reused=0, computed=0)
        store.directory.mkdir(parents=True, exist_ok=True)
        _build_depth(self.inputs, self.outputs, d, self.engine, store)
        return store.reused, store.computed

    def has_depth(self, d: float) -> bool:
        return d in self.depths

    def _response(self, key: str, d: float) -> _Response:
        if (key, d) not in self.kernels:
            if key not in _KEYS or not self.has_depth(d):
                raise ValueError("No matching local GL4 response.")
            self.kernels.update(self._depth(d))
        return self.kernels[key, d]
