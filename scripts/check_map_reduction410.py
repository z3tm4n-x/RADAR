"""4.10.1: reduce cached McIlwain v6 raw integral rows, without tracing or writing caches."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from radar.erb import ErbModelInput, irbem, mcilwain as lm
from radar.local_cache import CacheEntry, local_cache
from radar.shielding.mission_grids import mission_source_models
from radar.solar_activity.model import build_calculation_solar_activity
from scripts.compare_spectra410 import store_csv
from scripts.stage410_plan import Case, ORBITS

W = np.array([82.0, 55.1, 34.5, 21.3, 11.7])
YEAR = 365.25 * 86400
PEAK = {"proton": "AP8MIN", "electron": "AE8MAX"}


@contextmanager
def cache_only(root, fallback):
    if not root.is_dir() or not fallback.is_dir():
        raise FileNotFoundError("Both input cache directories must exist")
    original = CacheEntry.load

    def load(entry, limit):
        for candidate in (entry, replace(entry, path=fallback / entry.path.name)):
            payload = original(candidate, limit)
            if payload is not None and len(payload) == limit:
                return payload
        raise FileNotFoundError(f"Unverified or missing raw cache: {entry.path.name}")

    def forbidden(*args, **kwargs):
        raise AssertionError("Cache-only replay: no fresh solves or writes")

    with (
        local_cache(root),
        patch.object(CacheEntry, "load", load),
        patch.object(CacheEntry, "store", forbidden),
        patch.object(lm, "_lookup_block", forbidden),
        patch.object(irbem, "_trace_chunk", forbidden),
    ):
        yield


class Reduction:
    """Differentiate locally before averaging. Keep signed differences until final output."""

    def __init__(self):
        self.means = {}
        self.peaks = {}
        self.edges = {}
        self.samples = {}

    def begin(self, name, edges, weights):
        if name in self.edges and self.edges[name] != edges:
            raise ValueError("Inconsistent thresholds")
        self.edges[name] = edges
        self.peaks.setdefault(name, np.zeros(len(edges) - 1))
        self.samples.setdefault(name, 0)
        if weights is not None:
            if (
                name in self.means
                or not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0)
                or np.any(weights <= 0)
            ):
                raise ValueError("Expected one normalized time grid per map")
            self.means[name] = np.zeros(len(edges) - 1)
        elif name not in PEAK.values() or name not in self.means:
            raise ValueError("Unexpected peak probe")

    def accumulate(self, name, indices, values, weights):
        density = (values[:, :-1] - values[:, 1:]) / np.diff(self.edges[name])
        self.samples[name] += len(indices)
        self.peaks[name] = np.maximum(self.peaks[name], density.max(axis=0))
        if weights is not None:
            # Absent rows retain their time, they are never redistributed.
            self.means[name] += weights[indices] @ density

    def evaluate(self, table, track, edges, *, weights=None, **options):
        time_weights = weights
        if weights is None and table.name not in self.means:
            time_weights = np.full(len(track.shell), 1.0 / len(track.shell))
        self.begin(table.name, edges, time_weights)

        def capture(*args):
            for indices, values, flags in _batches(*args):
                self.accumulate(table.name, indices, values, time_weights)
                yield indices, values, flags

        with patch.object(lm, "_map_batches", capture):
            return _evaluate(table, track, edges, weights=weights, **options)

    def products(self, particle):
        name = PEAK[particle]
        low, high = (self.means[name[:3] + suffix] for suffix in ("MIN", "MAX"))
        annual = [(1 - t) * low + t * high for t in (W - 7.1) / (107.4 - 7.1)]
        return {
            "maximum_flux": self.peaks[name],
            "mission_fluence": YEAR * np.maximum(0, sum(annual)),
        }


_batches = lm._map_batches
_evaluate = lm._evaluate_map


def compare(expected, actual):
    actual = np.asarray(actual)
    if actual.shape != expected.shape or not np.array_equal(expected == 0, actual == 0):
        raise ValueError("Unpaired zero or shape mismatch")
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0, equal_nan=False)
    return float(np.max(np.abs(actual / np.where(expected == 0, 1, expected) - (expected != 0))))


def replay(name, folder):
    config = Case(name, "8", "peak").expected()
    model = mission_source_models(config)[2]
    archive = json.loads((folder / f"{name}.json").read_bytes())
    if (
        archive["version"] != model.version
        or archive["orbit"] != name
        or archive["grids"][0]["scale"] != 1
    ):
        raise ValueError("Expected matching v6 base grid")
    audit = Reduction()
    with patch.object(lm, "_evaluate_map", audit.evaluate):
        run = model.calculate(ErbModelInput(config, build_calculation_solar_activity(config)))
    live = {f"{p.spectrum.particle.value} {p.kind.value}": p.spectrum for p in run.products}
    for particle, peak in PEAK.items():
        edges = audit.edges[peak]
        for kind, expected in audit.products(particle).items():
            key = f"{particle} {kind}"
            s, old = live[key], archive["grids"][0]["spectra"][key]
            if s.bin_edges != edges or list(edges) != old["edges"] or s.y_unit.value != old["unit"]:
                raise ValueError("Different energy grid or unit")
            yield dict(
                orbit=name,
                particle=particle,
                kind=kind,
                channels=len(expected),
                zeros=int(np.count_nonzero(expected == 0)),
                peak_map_rows=audit.samples[peak],
                vs_live=compare(expected, s.y),
                vs_saved=compare(expected, old["y"]),
                integral=float(expected @ np.diff(edges)),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("fallback", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = []
    with cache_only(args.archive / "cache", args.fallback):
        for orbit in ORBITS:
            rows.extend(replay(orbit, args.archive))
            print(orbit, max(r["vs_live"] for r in rows[-4:]), flush=True)
    store_csv(args.output, rows)
