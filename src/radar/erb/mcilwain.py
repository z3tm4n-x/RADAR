"""Experimental AE8/AP8 with map-specific McIlwain coordinates, separate from v4."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import NDArray

from radar.core.profiles import (
    AE8_AP8_FIELDS_DOCUMENT,
    AE8_AP8_RADBELT_DOCUMENT,
    SourceModelFamily,
    SourceModelMetadata,
)
from radar.core.products import SpectrumProduct
from radar.core.types import (
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.erb.constants import EARTH_REFERENCE_RADIUS_KM, ERB_SECONDS_PER_YEAR
from radar.erb.irbem import (
    AE8_LIMITS,
    AP8_LIMITS,
    DIPOLE_NT,
    SPACEPY_VERSION,
    Track,
    historical_tracks,
)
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
from radar.erb.orbit import sample_erb_orbit_grid
from radar.erb.radbelt import RadbeltAscMap
from radar.erb.resources import load_ae8_ap8_radbelt_maps
from radar.solar_activity.model import MissionSolarActivity

# Only thresholds inside the IRBEM wrapper bounds. Close the last interval
# at the actual bound; do not extend the logarithmic grid past it.
_PROTON_EDGES = (*[e for e in AE8_AP8_PROTON_ENERGIES_MEV if e < 300.], 300.)
_ELECTRON_EDGES = (*[e for e in AE8_AP8_ELECTRON_ENERGIES_MEV if e < 7.], 7.)
_EXPERIMENTAL = (
    "Experimental historical AE8/AP8: contour support and per-channel orbit "
    "sampling convergence are not established; not an OST Appendix A result"
)


@dataclass(frozen=True)
class _State:
    field: str
    valid: NDArray[np.bool_]
    mean_gt: NDArray[np.float64]
    peak: NDArray[np.float64]
    unavailable_peak_bins: tuple[int, ...]
    rising_pairs: int
    outside_last_row: int

    @property
    def count(self) -> int:
        return int(self.valid.sum())


def _evaluate_map(
    table: RadbeltAscMap, track: Track, edges: tuple[float, ...], *, proton: bool,
) -> _State:
    """Evaluate native integral thresholds. Unknown samples keep their time weight."""
    valid = track.in_range(AP8_LIMITS if proton else AE8_LIMITS)
    if not len(valid):
        raise ValueError("Empty historical field track.")
    widths = np.diff(edges)
    total = np.zeros(len(edges))
    peak = np.full(len(widths), -np.inf)
    rises = 0
    boundary = 0
    for i in np.flatnonzero(valid):
        shell = float(track.shell[i])
        logs = table.log_integral_flux_gt_e(
            l_shell=shell, b_over_b0=float(track.ratio[i]), energies_mev=edges,
        )
        integral = np.array([10.**x if x > 0 else 0. for x in logs])
        total += integral
        # The outermost populated AP8 proton contour is at scaled L=13516.
        if proton and shell > 13516 / 2048 and integral[0] > 0:
            boundary += 1
        delta = -np.diff(integral)
        rises += int(np.count_nonzero(delta < 0))
        # Never turn an inversion into a positive peak by taking abs.
        np.maximum(peak, delta / widths, out=peak)
    invalid = tuple(np.flatnonzero(peak < 0).tolist()) if valid.any() else ()
    peak[peak < 0] = 0.
    return _State(track.field, valid, total / len(valid), peak, invalid, rises, boundary)


def _coverage(
    required: list[tuple[str, _State]],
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

    model = "ae8_ap8_mcilwain"
    version = "ae8_ap8_radbelt_mcilwain_v5"
    document = AE8_AP8_RADBELT_DOCUMENT

    @property
    def metadata(self) -> SourceModelMetadata:
        return SourceModelMetadata(
            source=RadiationSource.ERB, model_family=SourceModelFamily.AE8_AP8_MCILWAIN,
            name=self.model, document=self.document, version=self.version,
        )

    def calculate(self, model_input: ErbModelInput) -> ErbModelResult:
        orbit = model_input.config.orbit
        samples = sample_erb_orbit_grid(
            perigee_km=orbit.perigee_altitude_km, apogee_km=orbit.apogee_altitude_km,
            inclination_deg=orbit.inclination_deg, argument_of_perigee_deg=orbit.argument_of_perigee_deg,
            anomaly_samples=self.anomaly_samples, node_samples=self.node_samples,
        ).samples
        solar = _erb_solar_activity(
            model_input=model_input, configured=self.solar_activity, reference_start_year_override=None,
        )
        weight = _ost_erb_solar_max_fraction(
            mission=model_input.config.mission, reference_start_year=solar.reference_start_year,
            solar_activity=solar,
        )
        jc60, gsfc = historical_tracks(samples)
        if len(jc60.shell) != len(samples) or len(gsfc.shell) != len(samples):
            raise ValueError("Historical tracks must cover the original orbit grid.")
        common = (
            ("radbelt_coordinate_solver", "spacepy_irbem_mcilwain_lm"),
            ("radbelt_spacepy_version", SPACEPY_VERSION),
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
            ("radbelt_mean_denominator", str(len(samples))),
            ("radbelt_mean_weighting", "known_contributions_over_full_grid"),
            *common, *solar.metadata,
        ]
        for label, track in (("jc60", jc60), ("gsfc70", gsfc)):
            metadata.extend((
                (f"{label}_negative_lm_before_abs", str(track.negative_lm_count)),
                (f"{label}_missing_traces", str(int(np.isnan(track.shell).sum()))),
                (f"{label}_below_ratio_floor", str(int((track.ratio < 1).sum()))),
            ))
        maps = load_ae8_ap8_radbelt_maps()
        products = []
        integrals = []
        for particle, edges, prefix, high_field in (
            (Particle.PROTON, _PROTON_EDGES, "AP8", gsfc),
            (Particle.ELECTRON, _ELECTRON_EDGES, "AE8", jc60),
        ):
            proton = particle is Particle.PROTON
            low = _evaluate_map(maps[prefix + "MIN"], jc60, edges, proton=proton)
            high = _evaluate_map(maps[prefix + "MAX"], high_field, edges, proton=proton)
            for phase, state in (("min", low), ("max", high)):
                name = f"radbelt_{prefix.lower()}{phase}"
                metadata.extend(((name + "_field", state.field), (name + "_retained", str(state.count))))
            outputs, integral = self._products(
                particle, prefix, edges, low, high, weight,
                model_input.lifetime_years * ERB_SECONDS_PER_YEAR, common,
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
        high: _State, weight: float, seconds: float, common: tuple[tuple[str, str], ...],
    ) -> tuple[list[SpectrumProduct], ErbIntegralSpectrum]:
        minimum, maximum = (prefix + "MIN", low), (prefix + "MAX", high)
        peak = minimum if particle is Particle.PROTON else maximum
        needed = [item for w, item in ((1 - weight, minimum), (weight, maximum)) if w > 0]
        mean_meta, mean_reasons = _coverage(needed)
        peak_meta, peak_reasons = _coverage([peak])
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
