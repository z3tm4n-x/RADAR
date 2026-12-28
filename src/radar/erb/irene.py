"""Engineering ERB model using local IRENE Mean maps, not a normative OST lookup."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
import hashlib
from math import ceil, cos, floor, fsum, isclose, pi, radians, sin, sqrt
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from radar.core.profiles import IRENE_DOCUMENT, SourceModelFamily, SourceModelMetadata
from radar.core.products import SpectrumProduct
from radar.core.project import OrbitConfig
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene_cli import run_irene, verify_installation
from radar.erb.irene_cache import Block, block_entry, read_blocks, write_blocks
from radar.local_cache import cache_directory
from radar.erb.irene_io import IRENE_VERSION, IreneSamples
from radar.erb.model import ErbModelInput, ErbModelResult, _erb_product, _erb_spectrum
from radar.erb.orbit import ErbOrbitSample
from radar.erb.trajectory import TRACK_ORBITS, recommended_erb_steps, sample_erb_trajectory
from radar.erb.workers import mean_limit, ordered_pairs
from radar.geomagnetic.ost import EARTH_RADIUS_KM
from radar.geomagnetic.ost_orbit import OST_GRAVITATIONAL_PARAMETER_KM3_S2, sample_ost_orbit_times

if TYPE_CHECKING:
    from radar.erb.irene_replay import IreneBlockReplay


# IRENE 1.58.001 User's Guide, p. 81: the databases interpolate linearly
# between these energies. No sampled segment should cross a database knot.
AP9_KNOTS_MEV = (
    0.1,
    0.2,
    0.4,
    0.6,
    0.8,
    1.0,
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    15.0,
    20.0,
    30.0,
    50.0,
    60.0,
    80.0,
    100.0,
    150.0,
    200.0,
    300.0,
    400.0,
    700.0,
    1200.0,
    2000.0,
)
AE9_KNOTS_MEV = (
    0.04,
    0.07,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
    6.5,
    7.0,
    8.5,
    10.0,
)


def _grid(anchors: tuple[float, ...], knots: tuple[float, ...]) -> tuple[float, ...]:
    # Retain comparison energies and interior points for the peak envelope.
    # The CLI echoes six significant digits.
    samples = {
        float(f"{x:.6g}")
        for a, b in zip(anchors, anchors[1:])
        for x in np.geomspace(a, b, 8, endpoint=False)
    }
    return tuple(sorted(samples.union(knots, anchors)))


AP9_MEV = _grid(
    (0.1, 0.2, 0.6, 1.25, 3.0, 5.0, 12.5, 30.0, 50.0, 125.0, 300.0, 2000.0), AP9_KNOTS_MEV
)
AE9_MEV = _grid((0.04, 0.16, 0.35, 0.6, 0.9, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 10.0), AE9_KNOTS_MEV)


def _period(orbit: OrbitConfig) -> float:
    a = EARTH_RADIUS_KM + (orbit.perigee_altitude_km + orbit.apogee_altitude_km) / 2
    return 2 * pi * sqrt(a**3 / OST_GRAVITATIONAL_PARAMETER_KM3_S2)


def _transport_parameter(particle: Particle, *, fallback: bool = False) -> tuple[str, str]:
    if particle is Particle.ELECTRON:
        return "irene_electron_exit_grid", "include_lower_range_table_knots"
    if particle is Particle.PROTON:
        # A refined mission can supply a separate GL4 transport operator.
        key = "irene_secondary_fallback" if fallback else "irene_secondary_source"
        return key, "linear_adaptive_midpoints"
    raise ValueError("IRENE AE9/AP9 requires electrons or protons.")


def irene_steps(orbit: OrbitConfig) -> int:
    """Keep the original ten-second cells, halving each for entirely low orbits."""
    steps = recommended_erb_steps(orbit)
    if orbit.perigee_altitude_km < 2000:
        steps = max(steps, ceil(_period(orbit) / 10.0))
        if orbit.apogee_altitude_km < 2000:
            steps *= 2
    return steps


def irene_trajectory(
    orbit: OrbitConfig, steps: int, epoch_mjd: float
) -> tuple[tuple[ErbOrbitSample, ...], np.ndarray]:
    """Ten equal-time midpoint revolutions; node longitude 0 at epoch."""
    samples = sample_erb_trajectory(orbit, steps_per_orbit=steps, orbits=TRACK_ORBITS)
    dt = _period(orbit) / steps
    xyz = np.array(
        [
            (
                s.radius_km * sin(s.theta_rad) * cos(s.longitude_rad),
                s.radius_km * sin(s.theta_rad) * sin(s.longitude_rad),
                s.radius_km * cos(s.theta_rad),
            )
            for s in samples
        ]
    )
    times = epoch_mjd + (np.arange(len(samples)) + 0.5) * dt / 86400
    return samples, np.column_stack((times, xyz))


_PEAK_SUBDIVISIONS = 8
_PEAK_CANDIDATES = 3


def _peak_ticks(flux: np.ndarray, *, block_starts: tuple[int, ...] = (0,)) -> np.ndarray:
    """Extra instants in units of 1/8 base step from the common time origin.

    Bracket the strongest local maxima separately for each energy, including
    one-sided peaks at the ends. Flat tops need just one candidate. Never
    count a base midpoint twice. For disjoint equal-length windows, supply
    each start in whole base steps; never compare or refine across a gap.
    """
    if not block_starts or not len(flux) or len(flux) % len(block_starts):
        raise ValueError("Expected complete, equally sized IRENE windows.")
    width = len(flux) // len(block_starts)
    if block_starts[0] < 0 or any(b - a < width for a, b in zip(block_starts, block_starts[1:])):
        raise ValueError("IRENE windows must be ordered and disjoint.")
    centers: set[int] = set()
    for channel in flux.T:
        blocks = channel.reshape(-1, width)
        peaks = blocks > 0
        peaks[:, 1:] &= blocks[:, 1:] > blocks[:, :-1]
        peaks[:, :-1] &= blocks[:, :-1] >= blocks[:, 1:]
        indices = np.flatnonzero(peaks)
        if len(indices) > _PEAK_CANDIDATES:
            indices = indices[np.argsort(-channel[indices], kind="stable")[:_PEAK_CANDIDATES]]
        centers.update(indices.tolist())

    factor = _PEAK_SUBDIVISIONS
    ticks: set[int] = set()
    for index in centers:
        block, local = divmod(index, width)
        center = local * factor + factor // 2
        start = block_starts[block] * factor
        for offset in range(1 - factor, factor):
            if offset and 0 <= center + offset <= width * factor:
                ticks.add(start + center + offset)
    return np.array(sorted(ticks), dtype=int)


def _peak_positions(
    orbit: OrbitConfig, steps: int, epoch_mjd: float, ticks: np.ndarray
) -> np.ndarray:
    dt = _period(orbit) / steps / _PEAK_SUBDIVISIONS
    return _positions_at_seconds(orbit, epoch_mjd, ticks * dt)


def _positions_at_seconds(orbit: OrbitConfig, epoch_mjd: float, times: np.ndarray) -> np.ndarray:
    """Keep the perigee, secular motion and Earth rotation tied to a single epoch."""
    samples = sample_ost_orbit_times(orbit, tuple(times.tolist()))
    xyz = []
    for sample in samples:
        theta = radians(90.0 - sample.latitude_deg)
        lon = radians(sample.longitude_deg)
        r = sample.radius_km
        xyz.append((r * sin(theta) * cos(lon), r * sin(theta) * sin(lon), r * cos(theta)))
    return np.column_stack((epoch_mjd + times / 86400, xyz))


class _PeakBrackets:
    """Keep the two neighbours of each winning midpoint, even across blocks."""

    def __init__(self, channels: int) -> None:
        self.triples = np.full((channels, 3), np.nan)
        self.previous = 0.0

    def update(
        self, times: NDArray[np.float64], channels: NDArray[np.intp], rows: NDArray[np.intp]
    ) -> None:
        if (not len(times) or not np.isfinite(times).all() or times[0] <= self.previous
                or np.any(np.diff(times) <= 0)):
            raise ValueError("Invalid IRENE midpoint sequence.")
        # A maximum on the last row of the previous block was missing its right neighbour.
        pending = np.isfinite(self.triples[:, 1]) & np.isnan(self.triples[:, 2])
        self.triples[pending, 2] = times[0]
        padded = np.r_[self.previous, times, np.nan]
        self.triples[channels] = padded[rows[:, None] + np.arange(3)]
        self.previous = float(times[-1])

    def instants(self, seconds: float) -> NDArray[np.float64]:
        triples = self.triples[np.isfinite(self.triples[:, 1])]
        if self.previous >= seconds:
            raise ValueError("IRENE midpoint outside mission.")
        left, center, right = triples.T
        right = np.where(np.isnan(right), seconds, right)
        # Separate spacing on the two sides. No extrapolation across launch or end.
        offsets = np.arange(1, _PEAK_SUBDIVISIONS) / _PEAK_SUBDIVISIONS
        times = np.concatenate([
            center[:, None] + (side - center)[:, None] * offsets for side in (left, right)
        ])
        return np.unique(times)


class _MissionIntegral:
    """Reduce validated omnidirectional rows without retaining a full mission in memory."""

    def __init__(self, knots: tuple[float, ...], grid: tuple[float, ...]) -> None:
        if grid[0] < knots[0] or grid[-1] > knots[-1]:
            raise ValueError("IRENE mission grid outside database knots.")
        self.knots = np.asarray(knots)
        self.grid = np.asarray(grid)
        self.fluence = np.zeros(len(grid))
        self.peak = np.zeros(len(grid))
        self.brackets = _PeakBrackets(len(grid))
        self.rows = 0
        self.diagnostics: Counter[str] = Counter()
        self.flux_files = hashlib.sha256()
        self.adiabat_files = hashlib.sha256()

    def _expand(self, data: IreneSamples, n: int) -> NDArray[np.float64]:
        y = data.flux
        if (
            n <= 0
            or y.shape != (n, len(self.knots))
            or data.lm90.shape != (n,)
            or data.missing_pair90.shape != (n,)
            or not np.isfinite(y).all()
            or np.any(y < 0)
            or np.any(y >= 1e30)
        ):
            raise ValueError("Invalid or missing full-mission IRENE rows.")
        # Database segments are linear in energy. Interpolate each simultaneous
        # row first: between knots, interpolating the envelope can overstate it.
        return np.array([np.interp(self.grid, self.knots, row) for row in y])

    def probe(self, data: IreneSamples, times: NDArray[np.float64]) -> NDArray[np.intp]:
        """Update only the envelope, retaining the probe argmax for each channel."""
        expanded = self._expand(data, len(times))
        np.maximum(self.peak, expanded.max(axis=0), out=self.peak)
        return np.asarray(expanded.argmax(axis=0), dtype=np.intp)

    def observe(
        self, data: IreneSamples, dt: NDArray[np.float64], times: NDArray[np.float64] | None = None
    ) -> None:
        expanded = self._expand(data, len(dt))
        maximum = expanded.max(axis=0)
        if times is not None:
            if times.shape != dt.shape:
                raise ValueError("Mismatched IRENE midpoint count.")
            # Strict improvement and first argmax make ties independent of block boundaries.
            channels = np.flatnonzero(maximum > self.peak)
            rows = np.asarray(expanded.argmax(axis=0), dtype=np.intp)
            self.brackets.update(times, channels, rows[channels])
        self.fluence += dt @ expanded
        np.maximum(self.peak, maximum, out=self.peak)
        self.rows += len(dt)
        self.diagnostics.update(data.diagnostics())
        self.flux_files.update(bytes.fromhex(data.flux_sha256))
        self.adiabat_files.update(bytes.fromhex(data.adiabat_sha256))


def _utc_peak_times(seconds: float, offset_s: float = 1.0) -> NDArray[np.float64]:
    """Bracket UTC day changes in the Mean output, never using a time outside [0,T)."""
    if not np.isfinite(seconds) or seconds <= 0 or not 0 < offset_s <= 1:
        raise ValueError("Invalid IRENE mission length or UTC peak offset.")
    dates = np.arange(86400.0, seconds + offset_s, 86400.0)
    times = (dates[:, None] + [-offset_s, offset_s]).ravel()
    return times[(times >= 0) & (times < seconds)]


def _mission_peak_times(
    seconds: float, brackets: list[_PeakBrackets], offset_s: float = 1.0,
) -> NDArray[np.float64]:
    """One common trajectory for both maps; all additional observations have zero weight."""
    utc = _utc_peak_times(seconds, offset_s)
    return np.unique(np.concatenate([utc, *(b.instants(seconds) for b in brackets)]))


@dataclass(frozen=True)
class IreneErbModel:
    """Engineering preview. A map maximum is not a stochastic mission extreme."""

    home: Path | None = None
    steps_per_orbit: int | None = None

    model = "irene_ae9_ap9"
    document = IRENE_DOCUMENT
    version = f"irene_{IRENE_VERSION}_mean_v4"

    @property
    def metadata(self) -> SourceModelMetadata:
        return SourceModelMetadata(
            source=RadiationSource.ERB,
            model_family=SourceModelFamily.IRENE_AE9_AP9,
            name=self.model,
            document=self.document,
            version=self.version,
        )

    def calculate(self, model_input: ErbModelInput) -> ErbModelResult:
        config = model_input.config
        if config.irene_full_mission or config.irene_fast:
            raise ValueError("Full mission requested; refusing the IRENE ten-orbit preview.")
        epoch = (date(config.mission.launch_year, 1, 1) - date(1858, 11, 17)).days
        steps = self.steps_per_orbit
        if steps is None:
            steps = irene_steps(config.orbit)
        _, positions = irene_trajectory(config.orbit, steps, epoch)
        proton, electron = run_irene(positions, AP9_MEV, AE9_MEV, home=self.home)
        extra_p: IreneSamples | None = None
        extra_e: IreneSamples | None = None
        if config.assessment_mode is AssessmentMode.PEAK:
            ticks = np.union1d(_peak_ticks(proton.flux), _peak_ticks(electron.flux))
            if ticks.size:
                refined = _peak_positions(config.orbit, steps, epoch, ticks)
                extra_p, extra_e = run_irene(refined, AP9_MEV, AE9_MEV, home=self.home)
        window_seconds = _period(config.orbit) * TRACK_ORBITS
        common = (
            ("irene_version", IRENE_VERSION),
            ("irene_flux", "Mean/1PtDiff"),
            ("irene_energy_grid", "database_knots_and_comparison_grid"),
            ("source_energy_interpolation", "piecewise_linear"),
            ("irene_coordinates", "MJD_UTC_GEO_km"),
            ("irene_epoch_mjd", str(epoch)),
            ("irene_track", "equal_time_midpoints_node_0_deg"),
            ("irene_orbits", str(TRACK_ORBITS)),
            ("irene_window", "initial_consecutive_orbits"),
            ("irene_window_seconds", str(window_seconds)),
            ("irene_mission_representativeness", "not_established"),
            ("irene_steps_per_orbit", str(steps)),
            ("irene_total_samples", str(len(positions))),
            ("irene_solar_cycle", "not_applied"),
            ("irene_kp", "not_applied"),
        )
        metadata = list(common)
        seconds = model_input.lifetime_years * ERB_SECONDS_PER_YEAR
        products: list[SpectrumProduct] = []
        for particle, name, grid, data, extra in (
            (Particle.PROTON, "AP9", AP9_MEV, proton, extra_p),
            (Particle.ELECTRON, "AE9", AE9_MEV, electron, extra_e),
        ):
            support = (
                ("irene_flux_samples", str(len(data.flux))),
                *((f"irene_{key}", str(value)) for key, value in data.diagnostics().items()),
                ("irene_flux_sha256", data.flux_sha256),
                ("irene_adiabat_sha256", data.adiabat_sha256),
                _transport_parameter(particle),
            )
            metadata.extend((f"{name}_{key}", val) for key, val in support)
            products.extend(
                self._products(particle, name, grid, data, seconds, common + support, extra)
            )
        return ErbModelResult(
            spectra=tuple(p.spectrum for p in products),
            lifetime_years=model_input.lifetime_years,
            kp=model_input.kp,
            model=self.model,
            document=self.document,
            products=tuple(products),
            method_metadata=tuple(metadata),
        )

    def _products(
        self,
        particle: Particle,
        name: str,
        grid: tuple[float, ...],
        data: IreneSamples | _MissionIntegral,
        seconds: float,
        parameters: tuple[tuple[str, str], ...],
        extra: IreneSamples | Block | None = None,
        *,
        utc_offset_s: float = 1.0,
        peak_candidates: int = 1,
    ) -> list[SpectrumProduct]:
        # The CLI supplied an omnidirectional value at every time. AdiabatOut
        # at a single pitch angle cannot mask those values or change time weights.
        mission = isinstance(data, _MissionIntegral)
        fast = dict(parameters).get("irene_window") == "representative_turns"
        if isinstance(data, _MissionIntegral):
            n, positive = data.rows, data.diagnostics["lm_positive_90"]
            fluence, peak = data.fluence, data.peak
            mean = fluence / seconds
            reasons = [
                "IRENE Mean: full mission on the modelled orbit; time resolution and "
                "physical accuracy not certified. Not an OST ERB product."
            ]
            if fast:
                reasons = [
                    "IRENE Mean: representative turns only; 10% target not guaranteed. "
                    "Not an OST ERB product."
                ]
        else:
            n, positive = len(data.flux), int(data.positive_lm90.sum())
            mean = data.flux.mean(axis=0)
            fluence = mean * seconds
            peak = data.flux.max(axis=0)
            if isinstance(extra, IreneSamples):
                peak = np.maximum(peak, extra.flux.max(axis=0))
            reasons = [
                "IRENE Mean: first ten orbits only; mission representativeness not established. "
                "Not an OST ERB product."
            ]
        if positive != n:
            reasons.append(
                f"{name}: positive diagnostic Lm at 90 deg for {positive}/{n} "
                "samples; no flux rows dropped. Physical coverage not verified."
            )
        outputs = []
        for kind, quantity, unit, suffix, values, operator in (
            (
                RadiationProductKind.MEAN_FLUX,
                SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
                Unit.DIFFERENTIAL_FLUX,
                "mean_flux",
                mean,
                "mission_time_weighted_mean"
                if mission
                else "native_omnidirectional_mean_all_samples",
            ),
            (
                RadiationProductKind.MAXIMUM_FLUX,
                SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
                Unit.DIFFERENTIAL_FLUX,
                "maximum_flux",
                peak,
                "mission_sampled_mean_map_envelope" if mission else "sampled_mean_map_envelope",
            ),
            (
                RadiationProductKind.MISSION_FLUENCE,
                SpectrumQuantity.DIFFERENTIAL_FLUENCE,
                Unit.DIFFERENTIAL_FLUENCE,
                "mission_fluence",
                fluence,
                "mission_flux_time_integral"
                if mission
                else "stationary_window_mean_times_mission_seconds",
            ),
        ):
            issues = list(reasons)
            sampling = parameters
            if kind is RadiationProductKind.MAXIMUM_FLUX:
                issues.append(
                    "Per-energy maxima of Mean maps need not be simultaneous; "
                    "not a Monte Carlo mission extreme."
                )
                sampling += (("irene_peak_scope", "per_energy_not_necessarily_simultaneous"),)
                if mission and extra is not None:
                    size = extra.size if isinstance(extra, Block) else len(extra.flux)
                    counts = extra.counts if isinstance(extra, Block) else extra.diagnostics()
                    issues.append("Local and UTC day probes added; unresolved peaks are possible.")
                    sampling += (
                        ("irene_peak_method", "mission_midpoints_local_and_utc_brackets"),
                        ("irene_peak_candidates_per_channel", str(peak_candidates)),
                        ("irene_peak_subdivisions", str(_PEAK_SUBDIVISIONS)),
                        ("irene_peak_utc_offset_s", str(utc_offset_s)),
                        ("irene_peak_extra_samples", str(size)),
                        ("irene_peak_extra_weight_s", "0"),
                        ("irene_peak_flux_sha256", extra.flux_sha256),
                        ("irene_peak_adiabat_sha256", extra.adiabat_sha256),
                        *((f"irene_peak_{k}", str(v)) for k, v in counts.items()),
                    )
                elif mission:
                    issues.append("Discrete mission midpoints only; unresolved peaks are possible.")
                    sampling += (("irene_peak_method", "mission_cell_midpoints_only"),)
                elif isinstance(extra, IreneSamples):
                    sampling += (
                        ("irene_peak_method", "strongest_local_maxima_brackets"),
                        ("irene_peak_candidates_per_channel", str(_PEAK_CANDIDATES)),
                        ("irene_peak_subdivisions", str(_PEAK_SUBDIVISIONS)),
                        ("irene_peak_extra_samples", str(len(extra.flux))),
                        ("irene_peak_flux_sha256", extra.flux_sha256),
                        ("irene_peak_adiabat_sha256", extra.adiabat_sha256),
                    )
            elif kind is RadiationProductKind.MISSION_FLUENCE and not mission:
                issues.append("Stationary window extrapolation, not a full mission simulation.")
            spectrum = _erb_spectrum(
                energies_mev=grid,
                values=tuple(values.tolist()),
                quantity=quantity,
                y_unit=unit,
                particle=particle,
                model=f"{self.model}:{particle.value}:{suffix}",
                product_kind=kind,
                mission_seconds=seconds,
                version=self.version,
                document_refs=(self.document,),
                dataset_refs=(
                    f"{name}V15_runtime_tables.mat",
                    "igrfDB.h5",
                    "fastPhi_net.mat",
                    "fast_hmin_net.mat",
                ),
                transformation_name="irene_orbit_spectrum",
                sampling_parameters=(*sampling, ("irene_operator", "fast_" + operator if fast else operator)),
                completeness=SpectrumCompleteness.INCOMPLETE,
                incomplete_reasons=tuple(issues),
            )
            outputs.append(
                _erb_product(kind=kind, spectrum=spectrum, label=f"IRENE {name} Mean {suffix}")
            )
        return outputs


@dataclass(frozen=True)
class IreneMissionErbModel(IreneErbModel):
    """Mission Mean maps; only explicit fast projects may select a subset of turns."""

    block_rows: int = 10000
    scale: int = 1
    replay: IreneBlockReplay | None = None
    midpoint_version = f"irene_{IRENE_VERSION}_mean_mission_v1"
    utc_version = f"irene_{IRENE_VERSION}_mean_mission_v2"
    version = f"irene_{IRENE_VERSION}_mean_mission_v3"

    def __post_init__(self) -> None:
        if self.steps_per_orbit is not None:
            raise ValueError("The IRENE mission operator uses radius-dependent time cells.")
        if type(self.scale) is not int or self.scale not in (1, 2):
            raise ValueError("IRENE mission scale must be 1 or 2.")
        if type(self.block_rows) is not int or not 1 <= self.block_rows <= 400000 // self.scale:
            raise ValueError("Invalid mission block size.")
        if self.replay is not None:
            from radar.erb.irene_replay import IreneBlockReplay

            if not isinstance(self.replay, IreneBlockReplay) or self.scale != 2 or self.block_rows != 10000:
                raise ValueError("IRENE replay requires scale=2 and 10000 parent rows.")

    def calculate(self, model_input: ErbModelInput) -> ErbModelResult:
        config = model_input.config
        if not (config.irene_full_mission or config.irene_fast):
            raise ValueError("The IRENE full mission requires an explicit project selection.")
        if config.irene_fast and (self.scale != 1 or self.replay is not None):
            raise ValueError("Fast IRENE cannot replay or relabel an all-turn trajectory.")

        # Keep the optional mission module off the ten-orbit preview path.
        from radar.erb.irene_mission import Array, bisect_mission_block, mission_blocks

        epoch = (date(config.mission.launch_year, 1, 1) - date(1858, 11, 17)).days
        seconds = model_input.lifetime_years * ERB_SECONDS_PER_YEAR
        period = _period(config.orbit)
        complete = floor(seconds / period)
        species = (
            (Particle.PROTON, "AP9", AP9_MEV, _MissionIntegral(AP9_KNOTS_MEV, AP9_MEV)),
            (Particle.ELECTRON, "AE9", AE9_MEV, _MissionIntegral(AE9_KNOTS_MEV, AE9_MEV)),
        )
        replay = self.replay.open(config, self.version) if self.replay is not None else None
        # A cache never substitutes for the installed model or an explicit
        # reference replay. Both species must validate before either is used.
        root = cache_directory() if replay is None else None
        if root is not None:
            verify_installation(self.home)
        accumulators = species[0][3], species[1][3]

        limit = mean_limit()

        def run_pair(positions: NDArray[np.float64]) -> tuple[IreneSamples, IreneSamples]:
            if limit == 1:
                return run_irene(positions, AP9_KNOTS_MEV, AE9_KNOTS_MEV, home=self.home, workers=1)
            return run_irene(positions, AP9_KNOTS_MEV, AE9_KNOTS_MEV, home=self.home)

        def reduced(
            positions: NDArray[np.float64], weights: NDArray[np.float64] | None,
        ) -> tuple[Block, Block]:
            item = None
            if root is not None:
                item = block_entry(root, self.version, accumulators, positions, weights)
                cached = read_blocks(item, accumulators, len(positions), weights is None)
                if cached is not None:
                    return cached
            p_data, e_data = run_pair(positions)
            # Reduction reads only the immutable energy grids. No worker updates
            # mission sums, peak neighbours, diagnostics or running digests.
            parts = (Block.reduce(accumulators[0], p_data, len(positions), weights),
                     Block.reduce(accumulators[1], e_data, len(positions), weights))
            if item is not None:
                write_blocks(item, parts)
            return parts

        durations: list[float] = []
        sample = None
        if config.irene_fast:
            from radar.erb.irene_fast import clip_brackets, combine_probes, representative_turns

            sample = representative_turns(config.orbit, seconds, group=config.irene_fast_group)

        def checked() -> Iterator[tuple[Array, Array, Array]]:
            if sample is not None:
                n = len(sample.times)
                # Balance across up to three pairs even on shorter trajectories.
                count = min(n, 3 * ceil(n / (3 * self.block_rows)))
                for indices in np.array_split(np.arange(n), count):
                    times = sample.times[indices]
                    dt = sample.weights[indices]
                    durations.append(float(dt.sum()))
                    yield _positions_at_seconds(config.orbit, epoch, times), dt, times
                return
            right = 0.0
            # GEO times are MJD doubles; tolerate only their conversion noise.
            tolerance = max(1e-5, abs(float(np.spacing(epoch + seconds / 86400))) * 86400 * 4)
            for block in mission_blocks(config.orbit, epoch, seconds, block_rows=self.block_rows):
                if self.scale == 2:
                    block = bisect_mission_block(config.orbit, epoch, block)
                p, dt = block.positions, block.seconds
                if (
                    dt.ndim != 1
                    or not len(dt)
                    or p.shape != (len(dt), 4)
                    or not np.isfinite(p).all()
                    or not np.isfinite(dt).all()
                    or np.any(dt <= 0)
                    or np.any(np.diff(p[:, 0]) <= 0)
                ):
                    raise ValueError("Invalid IRENE mission midpoints or weights.")
                # A matching total alone cannot detect an overlap compensating for a gap.
                times = (p[:, 0] - epoch) * 86400
                ends = times + dt / 2
                if not np.allclose(times - dt / 2, np.r_[right, ends[:-1]], atol=tolerance, rtol=0):
                    raise ValueError("Gap or overlap in full-mission IRENE cells.")
                right = float(ends[-1])
                durations.append(float(dt.sum()))
                yield p, dt, times
            if not isclose(right, seconds, abs_tol=tolerance, rel_tol=0.0):
                raise ValueError("IRENE mission weights do not cover the requested lifetime.")

        def midpoints(data: tuple[Array, Array, Array]) -> tuple[Array, tuple[Block, Block]]:
            p, dt, times = data
            return times, reduced(p, dt)

        brackets = [a.brackets for a in accumulators]
        if sample is not None and sample.membership is not None:
            from radar.erb.irene_fast import paired_midpoints

            brackets = paired_midpoints(
                sample, config.orbit, epoch, self.block_rows, reduced, accumulators, limit, durations
            )
        elif replay is not None:
            for index, (p, dt, times) in enumerate(checked()):
                replay.observe(index, p, dt, times, species[0][3], species[1][3])
        else:
            for times, parts in ordered_pairs(midpoints, checked(), limit):
                for acc, part in zip(accumulators, parts, strict=True):
                    part.apply(acc, times)
        elapsed = fsum(durations)
        if not isclose(elapsed, seconds, abs_tol=1e-6, rel_tol=1e-12):
            raise ValueError("IRENE mission weights do not cover the requested lifetime.")
        if sample is not None and any(a.rows != len(sample.times) for a in accumulators):
            raise ValueError("IRENE did not cover all selected midpoints.")

        # Near a UTC day change the native Mean output can jump even on GEO.
        # Evaluate both sides independently of quadrature, never adding time.
        if sample is not None:
            for bracket in brackets:
                clip_brackets(bracket, period, seconds)
        offset = 0.5 if sample is not None else 1.0 / self.scale
        times = _mission_peak_times(seconds, brackets, offset)
        if replay is not None:
            replay.check_count(len(durations), len(times))
        positions = _positions_at_seconds(config.orbit, epoch, times)
        probes: tuple[Block | IreneSamples, ...]
        if sample is not None:
            def probe_part(p: Array) -> tuple[Block, Block]:
                return reduced(p, None)

            chunks = iter(np.array_split(positions, min(3, len(positions))))
            groups = list(ordered_pairs(probe_part, chunks, limit))
            probes = tuple(combine_probes([g[i] for g in groups]) for i in range(2))
        elif replay is None:
            probes = reduced(positions, None)
        else:
            samples_pair = run_pair(positions)
            replay.verify_probes(samples_pair)
            probes = samples_pair
        common = (
            ("irene_version", IRENE_VERSION),
            ("irene_flux", "Mean/1PtDiff"),
            ("irene_energy_grid", "database_knots_and_comparison_grid"),
            ("irene_energy_sampling", "native_knots_linear_per_row_before_reduction"),
            ("source_energy_interpolation", "piecewise_linear"),
            ("irene_coordinates", "MJD_UTC_GEO_km"),
            ("irene_epoch_mjd", str(epoch)),
            ("irene_track", "radius_dependent_cell_midpoints_node_0_deg"),
            ("irene_orbit_assumptions", "secular_motion_no_station_keeping"),
            ("irene_window", "representative_turns" if sample is not None else "full_mission"),
            *((("irene_fast_group", str(config.irene_fast_group)),)
              if config.irene_fast_group != 1 else ()),
            *((
                ("irene_turn_selection", sample.method),
                ("irene_selected_turns", str(len(sample.ids))),
                ("irene_selected_indices_zero_based", ",".join(map(str, sample.ids))),
                ("irene_peak_hash_format", "sha256_of_ordered_block_digests"),
                ("irene_fast_target_pct", "10"),
                ("irene_fast_verified_for_project", "false"),
            ) if sample is not None else ()),
            ("irene_window_seconds", str(seconds)),
            ("irene_complete_turns", str(complete)),
            ("irene_tail_seconds", str(seconds - complete * period)),
            ("irene_quadrature_weight_sum_s", str(elapsed)),
            ("irene_total_samples", str(species[0][3].rows)),
            ("irene_blocks", str(len(durations))),
            ("irene_block_rows", str(self.block_rows * self.scale)),
            ("irene_time_scale", str(self.scale)),
            ("irene_parent_block_rows", str(self.block_rows)),
            *((
                ("irene_midpoints", "verified_block_replay"),
                ("irene_blocks_sha256", self.replay.sha256),
            ) if self.replay is not None else ()),
            ("irene_time_convergence", "not_certified"),
            ("irene_solar_cycle", "not_applied"),
            ("irene_kp", "not_applied"),
        )
        metadata = list(common)
        products: list[SpectrumProduct] = []
        for (particle, name, grid, acc), extra in zip(species, probes, strict=True):
            if not isinstance(extra, (Block, IreneSamples)):
                raise ValueError("Invalid IRENE peak inputs.")
            if isinstance(extra, Block):
                extra.apply(acc, times)
            else:
                acc.probe(extra, times)
            support = (
                ("irene_flux_samples", str(acc.rows)),
                *((f"irene_{key}", str(value)) for key, value in acc.diagnostics.items()),
                ("irene_sha256_of_flux_file_digests", acc.flux_files.hexdigest()),
                ("irene_sha256_of_adiabat_file_digests", acc.adiabat_files.hexdigest()),
                _transport_parameter(particle, fallback=self.scale == 2 or config.irene_fast),
            )
            metadata.extend((f"{name}_{key}", val) for key, val in support)
            products.extend(
                self._products(
                    particle, name, grid, acc, seconds, common + support, extra, utc_offset_s=offset,
                    peak_candidates=len(brackets) // len(accumulators),
                )
            )
        return ErbModelResult(
            spectra=tuple(p.spectrum for p in products),
            lifetime_years=model_input.lifetime_years,
            kp=model_input.kp,
            model=self.model,
            document=self.document,
            products=tuple(products),
            method_metadata=tuple(metadata),
        )
