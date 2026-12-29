"""Experimental AE8/AP8 with map-specific McIlwain coordinates, separate from v4."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from math import lcm, sqrt

import numpy as np
from numpy.typing import NDArray

from radar.core.profiles import (
    AE8_AP8_FIELDS_DOCUMENT,
    AE8_AP8_RADBELT_DOCUMENT,
    SourceModelFamily,
    SourceModelMetadata,
)
from radar.core.products import SpectrumProduct
from radar.core.project import OrbitConfig
from radar.core.types import (
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.local_cache import cache_directory, entry
from radar.erb import radbelt
from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM, ERB_SECONDS_PER_YEAR
from radar.erb.irbem import (
    AE8_LIMITS,
    AP8_LIMITS,
    DIPOLE_NT,
    SPACEPY_VERSION,
    Track,
    historical_peak_track,
    historical_tracks,
)
from radar.erb.map_sampling import longitude_ring, probe_contours
from radar.erb.model import (
    AE8_AP8_ELECTRON_ENERGIES_MEV,
    AE8_AP8_MAP_DATASET_REFS,
    AE8_AP8_PROTON_ENERGIES_MEV,
    AE8_AP8_PROVISIONAL_REASON,
    ERB_WOLF_DATASET_REF,
    ErbIntegralSpectrum,
    ErbModelInput,
    ErbModelResult,
    _erb_product,
    _erb_solar_activity,
    _erb_spectrum,
    _ost_erb_solar_max_fraction,
)
from radar.erb.orbit import sample_erb_orbit_grid, sample_erb_orbit_point
from radar.erb.radbelt import RadbeltAscMap
from radar.erb.refinement import probe_periodic_peaks
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.erb.workers import ae8_pool
from radar.solar_activity.model import MissionSolarActivity

# Only thresholds inside the IRBEM wrapper bounds. Close the last interval
# at the actual bound; do not extend the logarithmic grid past it.
_PROTON_EDGES = (*[e for e in AE8_AP8_PROTON_ENERGIES_MEV if e < 300.], 300.)
_ELECTRON_EDGES = (*[e for e in AE8_AP8_ELECTRON_ENERGIES_MEV if e < 7.], 7.)
_EXPERIMENTAL = (
    "Experimental historical AE8/AP8: contour support and per-channel orbit "
    "sampling convergence are not established; not an OST Appendix A result"
)


def engineering_grid(orbit: OrbitConfig) -> tuple[int, int]:
    """A circular equatorial ensemble samples one longitude ring, not two axes."""
    if (orbit.perigee_altitude_km == orbit.apogee_altitude_km
            and orbit.inclination_deg in (0., 180.)):
        return 48, 36
    return 192, 144


@dataclass(frozen=True)
class _State:
    field: str
    valid: NDArray[np.bool_]
    mean_gt: NDArray[np.float64]
    peak: NDArray[np.float64]
    unavailable_peak_bins: tuple[int, ...]
    rising_pairs: int
    outside_last_row: int
    flags: NDArray[np.uint8]
    regular_peak: NDArray[np.float64]

    @property
    def count(self) -> int:
        return int(self.valid.sum())


_MAX_MAP_CELLS = 4_000_000


def _integral_rows(table: RadbeltAscMap, track: Track, edges: tuple[float, ...],
                   indices: NDArray[np.intp]) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Reuse the raw map lookup, never the Kepler weights, peaks or solar mixture."""
    n = len(indices)
    cols = len(edges)
    root = cache_directory()
    item = None
    size = n * cols
    if root is not None and type(table) is RadbeltAscMap and 0 < size <= _MAX_MAP_CELLS:
        h = sha256(repr((table.name, table.descriptor, table.fistep, edges, track.field,
                         track.irbem_sha256, SPACEPY_VERSION, n)).encode())
        h.update(np.asarray(table.map_values, dtype="<i8").tobytes())
        for axis in (track.shell, track.ratio):
            h.update(np.asarray(axis[indices], dtype="<f8").tobytes())
        item = entry(root, "radbelt-v1", h.digest())
        data = item.load(size * 9)
        if data is not None and len(data) == size * 9:
            cells = np.frombuffer(data, dtype="<f8", count=size).reshape(n, cols)
            masks = np.frombuffer(data, dtype=np.uint8, offset=size * 8).reshape(n, cols)
            if np.isfinite(cells).all() and (cells >= 0).all() and not (masks & radbelt.NO_TRACE).any():
                return cells, masks
    pool = ae8_pool()
    block = 2048 if n >= 16384 else 512
    shell, ratio = track.shell[indices], track.ratio[indices]
    if pool is None or n <= block or type(table) is not RadbeltAscMap:
        flux, trace = _lookup_block(table, edges, shell, ratio)
    else:
        flux = np.empty((n, cols), dtype="<f8")
        trace = np.empty((n, cols), dtype=np.uint8)
        slices = [slice(i, i + block) for i in range(0, n, block)]
        results = pool.map(partial(_lookup_block, table, edges),
                           (shell[s] for s in slices), (ratio[s] for s in slices))
        for s, (rows, bits) in zip(slices, results, strict=True):
            flux[s], trace[s] = rows, bits
    if item is not None:
        item.store(flux.tobytes() + trace.tobytes())
    return flux, trace


def _lookup_block(
    table: RadbeltAscMap, edges: tuple[float, ...],
    shell: NDArray[np.float64], ratio: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    cols = len(edges)
    flux = np.empty((len(shell), cols), dtype="<f8")
    trace = np.empty((len(shell), cols), dtype=np.uint8)
    for row in range(len(shell)):
        flags: list[int] = []
        logs = table.log_integral_flux_gt_e(
            l_shell=float(shell[row]), b_over_b0=float(ratio[row]),
            energies_mev=edges, trace=flags,
        )
        if len(flags) != cols or len(logs) != cols:
            raise ValueError("Incomplete RADBELT threshold trace.")
        trace[row] = flags
        flux[row] = [10.**x if x > 0 else 0. for x in logs]
    return flux, trace


def _map_batches(
    table: RadbeltAscMap, track: Track, edges: tuple[float, ...], valid: NDArray[np.bool_],
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.uint8]]]:
    # Keep temporary storage bounded on refined orbit grids. Do not reduce
    # per batch: the global time-weighted sum must retain its original order.
    indices = np.flatnonzero(valid)
    batch = max(1, _MAX_MAP_CELLS // len(edges))
    for start in range(0, len(indices), batch):
        subset = indices[start:start + batch]
        flux, markers = _integral_rows(table, track, edges, subset)
        yield subset, flux, markers


def _evaluate_map(
    table: RadbeltAscMap, track: Track, edges: tuple[float, ...], *, proton: bool,
    local: NDArray[np.float64] | None = None,
    weights: NDArray[np.float64] | None = None,
) -> _State:
    """Evaluate native integral thresholds. Unknown samples keep their time weight."""
    valid = track.in_range(AP8_LIMITS if proton else AE8_LIMITS)
    if not len(valid):
        raise ValueError("Empty historical field track.")
    if weights is not None and (
        weights.shape != valid.shape or not np.all(weights > 0)
        or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0.)
    ):
        raise ValueError("Expected normalized positive orbit time weights.")
    widths = np.diff(edges)
    if local is not None:
        if local.shape != (len(valid), len(widths)):
            raise ValueError("Unexpected local RADBELT grid.")
        local.fill(-np.inf)
    total = np.zeros(len(edges))
    peak = np.full(len(widths), -np.inf)
    flags = np.full((len(valid), len(edges)), radbelt.NO_TRACE, dtype=np.uint8)
    regular_peak = np.zeros(len(widths))
    rises = 0
    boundary = 0
    for indices, integral, markers in _map_batches(table, track, edges, valid):
        flags[indices] = markers
        # Preserve the left-to-right sum across batches. np.sum and a sum of
        # block totals can round differently. Never mutate cached map arrays.
        terms = integral.copy() if weights is None else integral * weights[indices, None]
        terms[0] += total
        np.add.accumulate(terms, axis=0, out=terms)
        total[:] = terms[-1]
        # The outermost populated AP8 proton contour is at scaled L=13516.
        if proton:
            boundary += int(np.count_nonzero(
                (track.shell[indices] > 13516 / 2048) & (integral[:, 0] > 0)
            ))
        density = -np.diff(integral, axis=1)
        rises += int(np.count_nonzero(density < 0))
        # Never turn an inversion into a positive peak by taking abs.
        density /= widths
        if local is not None:
            local[indices] = density
        np.maximum(peak, density.max(axis=0), out=peak)
        regular = (markers[:, :-1] | markers[:, 1:]) == 0
        best = density.max(axis=0, where=regular, initial=-np.inf)
        np.maximum(regular_peak, best, out=regular_peak)
    invalid = tuple(np.flatnonzero(peak < 0).tolist()) if valid.any() else ()
    peak[peak < 0] = 0.
    mean = total / len(valid) if weights is None else total
    return _State(track.field, valid, mean, peak, invalid, rises, boundary,
                  flags[:, :-1] | flags[:, 1:], regular_peak)


def _merge_peak(states: list[_State]) -> _State:
    """Pool peak evidence only. A negative pair is not an available zero."""
    first = states[0]
    # A batch with no usable trace cannot validate a missing channel.
    masks = [set(batch.unavailable_peak_bins) for batch in states if batch.count]
    missing = set.intersection(*masks) if masks else set()
    return replace(
        first, valid=np.concatenate([s.valid for s in states]),
        peak=np.maximum.reduce([s.peak for s in states]),
        regular_peak=np.maximum.reduce([s.regular_peak for s in states]),
        flags=np.concatenate([s.flags for s in states]),
        unavailable_peak_bins=tuple(sorted(missing)),
        rising_pairs=sum(s.rising_pairs for s in states),
        outside_last_row=sum(s.outside_last_row for s in states),
    )


def _probe_maps(
    orbit: OrbitConfig, maps: dict[str, RadbeltAscMap], width: int, rounds: int,
    grid: NDArray[np.float64], initial: tuple[_State, _State], true_anomaly: bool,
    irbem_sha256: str | None, seed_track: Track | None,
) -> tuple[_State, _State, int]:
    # Both peak maps use JC60. AP8MAX uses a different field for the mean only.
    protons, electrons = [initial[0]], [initial[1]]
    split = len(_PROTON_EDGES) - 1

    def evaluate(angles: list[tuple[float, float]]) -> tuple[Track, NDArray[np.float64]]:
        points = tuple(sample_erb_orbit_point(
            perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
            inclination_deg=orbit.inclination_deg, argument_of_perigee_deg=orbit.argument_of_perigee_deg,
            mean_anomaly_rad=None if true_anomaly else m,
            true_anomaly_rad=m if true_anomaly else None, raan_rad=node,
        ) for m, node in angles)
        track = historical_peak_track(points)
        if track.irbem_sha256 != irbem_sha256:
            raise ValueError("IRBEM binary changed during peak search.")
        local = np.empty((len(points), grid.shape[1]))
        protons.append(_evaluate_map(maps["AP8MIN"], track, _PROTON_EDGES,
                                     proton=True, local=local[:, :split]))
        electrons.append(_evaluate_map(maps["AE8MAX"], track, _ELECTRON_EDGES,
                                       proton=False, local=local[:, split:]))
        return track, local

    probe_periodic_peaks(grid, width, rounds, lambda angles: evaluate(angles)[1])
    extra = 0
    if seed_track is not None:
        for key in ("AP8MIN", "AE8MAX"):
            extra += probe_contours(seed_track, width, maps[key], lambda angles: evaluate(angles)[0])
    return _merge_peak(protons), _merge_peak(electrons), extra


def _map_diagnostics(
    required: list[tuple[str, _State]], weights: NDArray[np.float64] | None, *, peak: bool,
) -> list[tuple[str, str]]:
    """Audit the branches used at *both* bin edges without censoring TRARA.

    Counts are position/bin pairs, not lost flux. Include only required solar
    states; for the mean intersect at the same time and before summation.
    """
    flags = np.bitwise_or.reduce([state.flags for _, state in required])
    status = "regular"
    if np.all(flags & radbelt.NO_TRACE):
        status = "unavailable"
    elif np.any(flags):
        status = "limited"
    info = [("radbelt_map_support", status)]
    for label, bit in (
        ("empty_rows", radbelt.EMPTY_ROWS), ("one_sided", radbelt.ONE_SIDED),
        ("contour_end", radbelt.CONTOUR_END), ("log_floor", radbelt.LOG_FLOOR),
        ("special_energy", radbelt.SPECIAL_ENERGY), ("energy_limit", radbelt.OUTSIDE_ENERGY),
        ("degenerate", radbelt.DEGENERATE), ("no_trace", radbelt.NO_TRACE),
    ):
        info.append((f"radbelt_pairs_{label}", str(np.count_nonzero(flags & bit))))
    if peak:
        state = required[0][1]
        # A tie with a regular witness is sufficient. Never validate a zero
        # as a maximum just because there was no regular positive sample.
        affected = np.flatnonzero(state.peak > state.regular_peak)
        if len(affected):
            info.append(("radbelt_edge_peak_bins_zero_based", ",".join(map(str, affected))))
    else:
        fractions = np.average(flags == 0, axis=0, weights=weights)
        info.append(("radbelt_regular_time_fractions", ",".join(f"{v:.12g}" for v in fractions)))
    return info


def _coverage(
    required: list[tuple[str, _State]],
    weights: NDArray[np.float64] | None = None,
    *, peak: bool = False,
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """Worst-state peak and the weighted mean need not have the same coverage."""
    complete = np.logical_and.reduce([state.valid for _, state in required])
    total = len(complete)
    count = int(complete.sum())
    status = "covered" if count == total else "partial_contribution"
    if not any(state.count for _, state in required):
        status = "unavailable"
    metadata = [
        ("radbelt_trace_support", status),
        ("radbelt_total_samples", str(total)),
        ("radbelt_valid_samples", str(count)),
        ("radbelt_invalid_samples", str(total - count)),
        ("radbelt_required_maps", ",".join(name for name, _ in required)),
    ]
    reasons = [AE8_AP8_PROVISIONAL_REASON, _EXPERIMENTAL]
    diagnosis = _map_diagnostics(required, weights, peak=peak)
    metadata.extend(diagnosis)
    if dict(diagnosis)["radbelt_map_support"] != "regular":
        reasons.append("RADBELT: missing traces or boundary branches in native bins; "
                       "numerical zeros are not evidence of physical absence.")
    if not peak:
        fraction = weights[complete].sum() if weights is not None else count / total
        metadata.append(("radbelt_joint_time_fraction", f"{fraction:.12g}"))
    for name, state in required:
        prefix = f"radbelt_{name.lower()}"
        metadata.extend((
            (prefix + "_field", state.field),
            (prefix + "_retained", str(state.count)),
            (prefix + "_rising_pairs", str(state.rising_pairs)),
            (prefix + "_outside_last_row", str(state.outside_last_row)),
        ))
        if state.count != total:
            reasons.append(
                f"{name}: {total - state.count}/{total} traces missing or outside L range; "
                "missing flux is unknown, not zero"
            )
        if state.rising_pairs:
            reasons.append(f"{name}: {state.rising_pairs} local integral pairs increase with energy")
        if state.outside_last_row:
            reasons.append(
                f"{name}: {state.outside_last_row} positive samples beyond last populated AP8 L row"
            )
    return tuple(metadata), tuple(reasons)


@dataclass(frozen=True)
class McIlwainAe8Ap8ErbModel:
    """Offline historical alternative, never silently substituted for OST or v4."""

    anomaly_samples: int = 48
    node_samples: int = 36
    solar_activity: MissionSolarActivity | None = None
    peak_rounds: int = 0
    true_anomaly: bool = False
    adaptive_sampling: bool = False

    model = "ae8_ap8_mcilwain"
    version = "ae8_ap8_radbelt_mcilwain_v6"
    document = AE8_AP8_RADBELT_DOCUMENT

    def __post_init__(self) -> None:
        if type(self.peak_rounds) is not int or not 0 <= self.peak_rounds <= 16:
            raise ValueError("Expected 0 to 16 peak refinement rounds.")
        if type(self.true_anomaly) is not bool:
            raise ValueError("Expected a boolean anomaly-grid choice.")
        if type(self.adaptive_sampling) is not bool:
            raise ValueError("Expected a boolean adaptive sampling choice.")

    @property
    def metadata(self) -> SourceModelMetadata:
        return SourceModelMetadata(
            source=RadiationSource.ERB, model_family=SourceModelFamily.AE8_AP8_MCILWAIN,
            name=self.model, document=self.document, version=self.version,
        )

    def calculate(self, model_input: ErbModelInput) -> ErbModelResult:
        orbit = model_input.config.orbit
        maps = load_ae8_ap8_radbelt_maps()
        ring = (self.adaptive_sampling and orbit.inclination_deg in (0., 180.)
                and orbit.perigee_altitude_km == orbit.apogee_altitude_km)
        weights: NDArray[np.float64] | None
        if ring:
            if min(self.anomaly_samples, self.node_samples) < 1:
                raise ValueError("Expected positive phase and node counts.")
            # The standard 4:3 grid has this many distinct longitudes. Bound
            # custom coprime counts to avoid a quadratic growth in ring size.
            sectors = min(lcm(self.anomaly_samples, self.node_samples),
                          3 * max(self.anomaly_samples, self.node_samples))
            (jc60, gsfc), weights = longitude_ring(
                orbit.perigee_altitude_km, sectors, maps, historical_tracks,
            )
            size = len(weights)
        else:
            orbit_grid = sample_erb_orbit_grid(
                perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
                inclination_deg=orbit.inclination_deg,
                argument_of_perigee_deg=orbit.argument_of_perigee_deg,
                anomaly_samples=self.anomaly_samples, node_samples=self.node_samples,
                true_anomaly=self.true_anomaly,
            )
            size = len(orbit_grid.samples)
            weights = (np.tile(orbit_grid.phase_weights, self.node_samples) / self.node_samples
                       if orbit_grid.phase_weights else None)
            jc60, gsfc = historical_tracks(orbit_grid.samples)
        solar = _erb_solar_activity(
            model_input=model_input, configured=self.solar_activity, reference_start_year_override=None,
        )
        weight = _ost_erb_solar_max_fraction(
            mission=model_input.config.mission, reference_start_year=solar.reference_start_year,
            solar_activity=solar,
        )
        if jc60.irbem_sha256 != gsfc.irbem_sha256:
            raise ValueError("Inconsistent IRBEM binaries for historical fields.")
        if len(jc60.shell) != size or len(gsfc.shell) != size:
            raise ValueError("Historical tracks must cover the original orbit grid.")
        common = (
            ("radbelt_grid", f"ring:{size}" if ring else f"{self.anomaly_samples}x{self.node_samples}"),
            ("radbelt_anomaly_grid", "longitude" if ring else "true" if weights is not None else "mean"),
            ("radbelt_sampling_policy", "adaptive_longitude_v1" if ring else
             "kepler_periodic_v1" if self.true_anomaly
             else "mean_anomaly_periodic_v1"),
            ("radbelt_coordinate_solver", "spacepy_irbem_mcilwain_lm"),
            ("radbelt_spacepy_version", SPACEPY_VERSION),
            ("radbelt_irbem_sha256", jc60.irbem_sha256 or "unrecorded"),
            ("radbelt_geo_radius_km", str(EARTH_REFERENCE_RADIUS_KM)),
            ("radbelt_reference_moment_nt", str(DIPOLE_NT)),
            ("radbelt_external_field", "none"),
            ("radbelt_b_over_b0", "Blocal_nT*abs(Lm)^3/31165.3; TRARA floor 1"),
            ("radbelt_differential_flux", "signed_integral_difference_over_bin_width"),
            ("radbelt_energy_grid", "bin_averages_10_per_decade_clipped_at_domain_end"),
        )
        metadata = [
            ("magnetic_coordinate_solver", "spacepy_irbem_mcilwain_lm"),
            ("anomaly_samples", str(self.anomaly_samples)),
            ("node_samples", str(self.node_samples)),
            ("solar_mode", "ost"),
            ("solar_fraction_max", f"{weight:.12g}"),
            ("peak_state", "AP8MIN,AE8MAX"),
            ("radbelt_mean_denominator", "1" if weights is not None else str(size)),
            ("radbelt_mean_weighting", "periodic_arc_length" if ring else
             "kepler_cell_time_over_full_grid" if weights is not None
             else "known_contributions_over_full_grid"),
            *common, *solar.metadata,
        ]
        for label, track in (("jc60", jc60), ("gsfc70", gsfc)):
            metadata.extend((
                (f"{label}_negative_lm_before_abs", str(track.negative_lm_count)),
                (f"{label}_missing_traces", str(int(np.isnan(track.shell).sum()))),
                (f"{label}_below_ratio_floor", str(int((track.ratio < 1).sum()))),
            ))
        products = []
        integrals = []
        split = len(_PROTON_EDGES) - 1
        grid = (np.empty((size, split + len(_ELECTRON_EDGES) - 1))
                if self.peak_rounds and not ring else None)
        p_min = _evaluate_map(maps["AP8MIN"], jc60, _PROTON_EDGES, proton=True,
                              local=None if grid is None else grid[:, :split], weights=weights)
        e_max = _evaluate_map(maps["AE8MAX"], jc60, _ELECTRON_EDGES, proton=False,
                              local=None if grid is None else grid[:, split:], weights=weights)
        p_peak, e_peak = p_min, e_max
        if grid is not None:
            p_peak, e_peak, extra = _probe_maps(
                orbit, maps, self.anomaly_samples, self.peak_rounds, grid, (p_min, e_max),
                weights is not None, jc60.irbem_sha256,
                jc60 if self.adaptive_sampling else None,
            )
            metadata.extend((
                ("radbelt_peak_rounds", str(self.peak_rounds)),
                ("radbelt_peak_extra_samples", str(len(p_peak.valid) - size)),
                ("radbelt_contour_probes", str(extra)),
            ))
        for particle, edges, prefix, low, high, peak_state in (
            (Particle.PROTON, _PROTON_EDGES, "AP8", p_min,
             _evaluate_map(maps["AP8MAX"], gsfc, _PROTON_EDGES, proton=True, weights=weights), p_peak),
            (Particle.ELECTRON, _ELECTRON_EDGES, "AE8",
             _evaluate_map(maps["AE8MIN"], jc60, _ELECTRON_EDGES, proton=False, weights=weights),
             e_max, e_peak),
        ):
            for phase, state in (("min", low), ("max", high)):
                name = f"radbelt_{prefix.lower()}{phase}"
                metadata.extend(((name + "_field", state.field), (name + "_retained", str(state.count))))
            outputs, integral = self._products(
                particle, prefix, edges, low, high, peak_state, weight,
                model_input.lifetime_years * ERB_SECONDS_PER_YEAR, common, weights,
            )
            products.extend(outputs)
            integrals.append(integral)

        return ErbModelResult(
            spectra=tuple(p.spectrum for p in products),
            lifetime_years=model_input.lifetime_years, kp=model_input.kp,
            model=self.model, document=self.document, products=tuple(products),
            integral_spectra=tuple(integrals), method_metadata=tuple(metadata),
        )

    def _products(
        self, particle: Particle, prefix: str, edges: tuple[float, ...], low: _State,
        high: _State, peak_state: _State, weight: float, seconds: float,
        common: tuple[tuple[str, str], ...], weights: NDArray[np.float64] | None,
    ) -> tuple[list[SpectrumProduct], ErbIntegralSpectrum]:
        minimum, maximum = (prefix + "MIN", low), (prefix + "MAX", high)
        peak = (minimum[0] if particle is Particle.PROTON else maximum[0], peak_state)
        needed = [item for w, item in ((1 - weight, minimum), (weight, maximum)) if w > 0]
        mean_meta, mean_reasons = _coverage(needed, weights)
        peak_meta, peak_reasons = _coverage([peak], peak=True)
        if dict(common).get("radbelt_anomaly_grid") == "longitude":
            peak_meta += (("radbelt_peak_rule", "adaptive_longitude_v1"),)
        elif self.peak_rounds:
            peak_meta += (
                ("radbelt_peak_rule", "periodic_plus_shared_contours_v3" if self.adaptive_sampling
                 else "periodic_local_maxima_5x5_plus_wide_v2"),
                ("radbelt_peak_rounds", str(self.peak_rounds)),
                ("radbelt_peak_extra_samples", str(len(peak_state.valid) - len(low.valid))),
            )
        if peak[1].unavailable_peak_bins:
            missing = ",".join(map(str, peak[1].unavailable_peak_bins))
            peak_meta += (("radbelt_unavailable_bins_zero_based", missing),)
            peak_reasons += (f"No nonnegative pair for peak bins {missing} (zero placeholders)",)
        # Average integral thresholds first. Do not lose the terminal channel
        # when only its upper threshold is zero, nor infer an infinite tail.
        integral = (1 - weight) * low.mean_gt + weight * high.mean_gt
        mean = -np.diff(integral) / np.diff(edges)
        inverted = np.flatnonzero(mean < 0)
        if len(inverted):
            bins = ",".join(str(int(i)) for i in inverted)
            mean_reasons += (f"Rising mean integrals: bins {bins} unavailable (zero placeholders)",)
            mean_meta += (("radbelt_unavailable_bins_zero_based", bins),)
            mean[inverted] = 0.
        label = f"AE8/AP8 McIlwain {particle.value}"
        name = f"{self.model}:{particle.value}"
        centers = tuple(sqrt(a * b) for a, b in zip(edges, edges[1:]))
        products = []
        for kind, quantity, unit, suffix, values in (
            (RadiationProductKind.MEAN_FLUX, SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
             Unit.DIFFERENTIAL_FLUX, "mean_flux", mean),
            (RadiationProductKind.MAXIMUM_FLUX, SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
             Unit.DIFFERENTIAL_FLUX, "maximum_flux", peak[1].peak),
            (RadiationProductKind.MISSION_FLUENCE, SpectrumQuantity.DIFFERENTIAL_FLUENCE,
             Unit.DIFFERENTIAL_FLUENCE, "mission_fluence", mean * seconds),
        ):
            is_peak = kind is RadiationProductKind.MAXIMUM_FLUX
            info, reasons = (peak_meta, peak_reasons) if is_peak else (mean_meta, mean_reasons)
            spectrum = _erb_spectrum(
                energies_mev=centers, bin_edges=edges, values=tuple(values.tolist()), quantity=quantity,
                y_unit=unit, particle=particle, model=f"{name}:{suffix}", product_kind=kind,
                mission_seconds=seconds, version=self.version,
                document_refs=(self.document, AE8_AP8_FIELDS_DOCUMENT),
                dataset_refs=(*AE8_AP8_MAP_DATASET_REFS[particle], ERB_WOLF_DATASET_REF),
                transformation_name="ae8_ap8_orbit_spectrum",
                sampling_parameters=(
                    *common, *info, ("radbelt_last_upper_mev", str(edges[-1])),
                    ("radbelt_l_domain", "1..11" if particle is Particle.PROTON else "1.2..12"),
                ),
                completeness=SpectrumCompleteness.INCOMPLETE, incomplete_reasons=reasons,
            )
            products.append(_erb_product(kind=kind, spectrum=spectrum, label=f"{label} {suffix}"))
        support = dict(mean_meta)["radbelt_trace_support"]
        return products, ErbIntegralSpectrum(
            energies_mev=edges, integral_flux_gt_e=tuple(integral.tolist()), particle=particle,
            model=f"{name}:mean_integral_flux", document=self.document,
            label=f"{label} mean integral flux ({support}, diagnostic)",
        )
