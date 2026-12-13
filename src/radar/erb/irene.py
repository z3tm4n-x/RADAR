"""Engineering ERB model using local IRENE Mean maps, not a normative OST lookup."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import ceil, cos, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np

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
from radar.erb.irene_cli import run_irene
from radar.erb.irene_io import IRENE_VERSION, IreneSamples
from radar.erb.model import ErbModelInput, ErbModelResult, _erb_product, _erb_spectrum
from radar.erb.orbit import ErbOrbitSample
from radar.erb.trajectory import TRACK_ORBITS, recommended_erb_steps, sample_erb_trajectory
from radar.geomagnetic.ost import EARTH_RADIUS_KM
from radar.geomagnetic.ost_orbit import OST_GRAVITATIONAL_PARAMETER_KM3_S2, sample_ost_orbit_times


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


def _transport_parameter(particle: Particle) -> tuple[str, str]:
    if particle is Particle.ELECTRON:
        return "irene_electron_exit_grid", "include_lower_range_table_knots"
    if particle is Particle.PROTON:
        return "irene_secondary_source", "linear_adaptive_midpoints"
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
        data: IreneSamples,
        seconds: float,
        parameters: tuple[tuple[str, str], ...],
        extra: IreneSamples | None = None,
    ) -> list[SpectrumProduct]:
        n = len(data.flux)
        # The CLI supplied an omnidirectional value at every time. AdiabatOut
        # at a single pitch angle cannot mask those values or change time weights.
        mean = data.flux.mean(axis=0)
        peak = data.flux.max(axis=0)
        if extra is not None:
            peak = np.maximum(peak, extra.flux.max(axis=0))
        reasons = [
            "IRENE Mean: first ten orbits only; mission representativeness not established. "
            "Not an OST ERB product."
        ]
        if not data.positive_lm90.all():
            reasons.append(
                f"{name}: positive diagnostic Lm at 90 deg for {data.positive_lm90.sum()}/{n} "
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
                "native_omnidirectional_mean_all_samples",
            ),
            (
                RadiationProductKind.MAXIMUM_FLUX,
                SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
                Unit.DIFFERENTIAL_FLUX,
                "maximum_flux",
                peak,
                "sampled_mean_map_envelope",
            ),
            (
                RadiationProductKind.MISSION_FLUENCE,
                SpectrumQuantity.DIFFERENTIAL_FLUENCE,
                Unit.DIFFERENTIAL_FLUENCE,
                "mission_fluence",
                mean * seconds,
                "stationary_window_mean_times_mission_seconds",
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
                if extra is not None:
                    sampling += (
                        ("irene_peak_method", "strongest_local_maxima_brackets"),
                        ("irene_peak_candidates_per_channel", str(_PEAK_CANDIDATES)),
                        ("irene_peak_subdivisions", str(_PEAK_SUBDIVISIONS)),
                        ("irene_peak_extra_samples", str(len(extra.flux))),
                        ("irene_peak_flux_sha256", extra.flux_sha256),
                        ("irene_peak_adiabat_sha256", extra.adiabat_sha256),
                    )
            elif kind is RadiationProductKind.MISSION_FLUENCE:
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
                sampling_parameters=(*sampling, ("irene_operator", operator)),
                completeness=SpectrumCompleteness.INCOMPLETE,
                incomplete_reasons=tuple(issues),
            )
            outputs.append(
                _erb_product(kind=kind, spectrum=spectrum, label=f"IRENE {name} Mean {suffix}")
            )
        return outputs
