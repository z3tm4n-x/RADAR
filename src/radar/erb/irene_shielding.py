"""Transport local IRENE spectra through a centred aluminium shell.

The MC operator acts on simultaneous rows, never on a precomputed envelope.
Only responses independent of the current intensity are shared between rows.
"""

from __future__ import annotations

from concurrent.futures import Executor
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar.core.profiles import IRENE_DOCUMENT
from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationProductKind, SpectrumCompleteness, SpectrumQuantity
from radar.core.units import Unit
from radar.erb.irene import (
    AE9_KNOTS_MEV,
    AE9_MEV,
    AP9_KNOTS_MEV,
    AP9_MEV,
    _transport_parameter,
)
from radar.erb.irene_io import IRENE_VERSION
from radar.erb.model import _erb_spectrum
from radar.erb.shielding import (
    _linear_incident_bins,
    calculate_erb_electron_shielding_spectrum,
    calculate_erb_proton_shielding_spectrum,
)
from radar.shielding import proton_al_secondary as secondary
from radar.shielding.proton_al_survival import apply_proton_nonelastic_survival_to_primary_spectrum
from radar.shielding.proton_incident_panels import _outside_reaction_support_at_every_depth
from radar.shielding.proton_windows import ap9_exit_window
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables

Array = NDArray[np.float64]
KNOTS = {"AP9": AP9_KNOTS_MEV, "AE9": AE9_KNOTS_MEV}
GRIDS = {"AP9": AP9_MEV, "AE9": AE9_MEV}


def incident_spectrum(name: str, values: Array, *, peak: bool, seconds: float) -> Spectrum1D:
    """Expand native knots to the checked RADAR grid. Fluence is already time-integrated."""
    particle = Particle.PROTON if name == "AP9" else Particle.ELECTRON
    return _erb_spectrum(
        energies_mev=GRIDS[name],
        values=tuple(np.interp(GRIDS[name], KNOTS[name], values).tolist()),
        quantity=SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
        if peak
        else SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        particle=particle,
        model="irene_scenario",
        product_kind=RadiationProductKind.MAXIMUM_FLUX
        if peak
        else RadiationProductKind.MISSION_FLUENCE,
        mission_seconds=seconds,
        version=f"irene_{IRENE_VERSION}_scenario_v1",
        document_refs=(IRENE_DOCUMENT,),
        dataset_refs=(name + "V15_runtime_tables.mat",),
        transformation_name="irene_orbit_spectrum",
        sampling_parameters=(
            ("irene_flux", "MonteCarlo" if peak else "Perturbed"),
            ("source_energy_interpolation", "piecewise_linear"),
            _transport_parameter(particle),
        ),
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=("IRENE diagnostic scenario; not an OST ERB product.",),
    )


class _IncidentResponse:
    """Picklable, read-only operator for one incident energy, without the parent caches."""

    def __init__(self, tables: ShieldingNormativeTables, thickness: float, edges: Array):
        self.depth = thickness
        self.edges = edges
        self.stop = tables.proton_al_range
        self.centers = ap9_exit_window(AP9_MEV, self.stop, thickness).centers
        self.kernel = tables.secondary_proton_kernel
        if not self.kernel.products:
            raise ValueError("Missing secondary proton products.")
        self.partition = secondary._prepare_exit_depth_partition(
            output_edges_mev=tuple(edges.tolist()),
            thickness_g_cm2=thickness,
            stopping_table=self.stop,
            kernel=self.kernel,
            options=secondary.DepthCrossingQuadrature(),
        )
        self.knots = secondary._secondary_incident_energy_knots(
            kernel=self.kernel, stopping_table=self.stop
        )
        cross = self.kernel.nonelastic_cross_section
        self.optical = (
            None
            if cross is None
            else secondary._build_nonelastic_optical_depth_table(
                stopping_table=self.stop, cross_section_table=cross
            )
        )

    def __call__(self, energy: float) -> Array:
        r = secondary._single_incident_secondary_response(
            entrance_energy_mev=energy,
            output_centers_mev=self.centers,
            output_edges_mev=tuple(self.edges.tolist()),
            thickness_g_cm2=self.depth,
            depth_steps=24,
            survival_integration_steps=64,
            stopping_table=self.stop,
            kernel=self.kernel,
            optical_depth_table=self.optical,
            incident_energy_knots=self.knots,
            exit_depth_knots_g_cm2=self.partition.knots_g_cm2,
            reuse_birth_survival_partition=True,
        )
        return np.asarray(r.counts)


class _SecondaryMatrix:
    """Build a conditional linear map from AP9 knots to secondary exit bin densities."""

    def __init__(
        self,
        tables: ShieldingNormativeTables,
        thickness: float,
        edges: Array,
        pool: Executor | None,
    ):
        self.response = _IncidentResponse(tables, thickness, edges)
        self.pool = pool
        self.edges = edges
        self.partition = self.response.partition
        self.responses: dict[float, Array] = {}
        self.maps: dict[int, Array] = {}

    def _matrix(self, last: int) -> Array:
        # The standard AP9 midpoint rule depends on the last active knot.
        # Interior zeros need no special treatment: their basis weights vanish.
        if last in self.maps:
            return self.maps[last]
        n = len(AP9_KNOTS_MEV)
        mask = (np.arange(n) <= last).astype(float)
        panels = _linear_incident_bins(incident_spectrum("AP9", mask, peak=True, seconds=1.0))
        bounds = panels.bin_edges
        support = self.response.kernel.incident_energy_support
        stop = self.response.stop
        if bounds is None or support is None:
            raise ValueError("Missing AP9 panel edges or reaction energy domain.")
        # All native knots are also on the refined grid. Linear interpolation
        # at a panel midpoint is therefore its exact bin mean.
        basis = np.array([np.interp(panels.x, AP9_KNOTS_MEV, unit) for unit in np.eye(n)])
        response = np.zeros((len(panels.x), len(self.edges) - 1))
        active = []
        for i, energy in enumerate(panels.x):
            lo, hi = bounds[i], bounds[i + 1]
            if not panels.y[i] or lo < stop.energy_mev[0] or hi > stop.energy_mev[-1]:
                continue
            if _outside_reaction_support_at_every_depth(
                energy, self.response.depth, stop, support.maximum_mev
            ):
                continue
            active.append((i, energy, hi - lo))
        # Parallelism ends at the response of one proton. Keep all energy
        # indices, interval widths, and the final reduction in their original order.
        missing = [e for _, e, _ in active if e not in self.responses]
        if self.pool is not None and len(missing) >= 4:
            results = self.pool.map(self.response, missing, chunksize=max(1, len(missing) // 24))
        else:
            results = map(self.response, missing)
        self.responses.update(zip(missing, results, strict=True))
        for i, energy, width in active:
            response[i] = width * self.responses[energy]
        self.maps[last] = (basis @ response) / np.diff(self.edges)
        return self.maps[last]

    def apply(self, rows: Array) -> Array:
        last = np.max(np.where(rows > 0, np.arange(rows.shape[1]), -1), axis=1)
        result = np.zeros((len(rows), len(self.edges) - 1))
        for end in np.unique(last[last >= 0]):
            selected = last == end
            result[selected] = rows[selected] @ self._matrix(int(end))
        return result


def _primary(tables: ShieldingNormativeTables, depth: float, source: Spectrum1D) -> Spectrum1D:
    if source.particle is Particle.PROTON:
        window = ap9_exit_window(source.x, tables.proton_al_range, depth)
        return apply_proton_nonelastic_survival_to_primary_spectrum(
            spectrum=source,
            stopping_table=tables.proton_al_range,
            cross_section_table=tables.al27_nonelastic_xs,
            thickness_g_cm2=depth,
            output_energy_centers_mev=window.centers,
            output_bin_edges_mev=window.edges,
        )
    return calculate_erb_electron_shielding_spectrum(
        spectrum=source, tables=tables, thickness_g_cm2=depth
    ).primary


class _Peak:
    """One realisation's maximum. No mutable peak state is shared between scenarios."""

    def __init__(self, size: int, protons: bool):
        self.envelope = np.zeros(size)
        self.primary = np.zeros(size)
        self.produced = np.zeros(size) if protons else None
        self.maximum = 0.0
        self.location: Array | None = None
        self.incident: Array | None = None


class _Transfer:
    """One species and depth. Only source-independent response maps are shared."""

    def __init__(
        self,
        name: str,
        depth: float,
        tables: ShieldingNormativeTables,
        seconds: float,
        *,
        peak: bool = True,
        pool: Executor | None = None,
    ):
        self.name = name
        self.depth = depth
        self.tables = tables
        self.seconds = seconds
        outputs = [
            _primary(tables, depth, incident_spectrum(name, row, peak=peak, seconds=seconds))
            for row in np.eye(len(KNOTS[name]))
        ]
        grid = outputs[0]
        if grid.bin_edges is None or any(
            o.x != grid.x or o.bin_edges != grid.bin_edges for o in outputs
        ):
            raise ValueError("Inconsistent IRENE output grid after aluminium.")
        self.x = grid.x
        self.edges = np.asarray(grid.bin_edges)
        self.matrix = np.asarray([o.y for o in outputs])
        self.secondary = (
            _SecondaryMatrix(tables, depth, self.edges, pool) if name == "AP9" else None
        )
        self.peaks: dict[int, _Peak] = {}

    def _apply(self, rows: Array) -> tuple[Array, Array | None]:
        primary = rows @ self.matrix
        produced = self.secondary.apply(rows) if self.secondary is not None else None
        return primary, produced

    def observe(self, rows: Array, positions: Array, member: int = 1) -> None:
        if member not in self.peaks:
            self.peaks[member] = _Peak(len(self.x), self.secondary is not None)
        state = self.peaks[member]
        primary, produced = self._apply(rows)
        total = primary if produced is None else primary + produced
        # A BLAS matrix-vector product can round differently for a final
        # batch of one. Reduce each spectrum in the same order so equal
        # maxima retain their first observation regardless of chunk size.
        band = np.sum(total * np.diff(self.edges), axis=1)
        if not np.isfinite(band).all() or np.any(total < 0):
            raise ValueError("Invalid transmitted IRENE flux.")
        state.envelope = np.maximum(state.envelope, total.max(axis=0))
        i = int(np.argmax(band))
        if band[i] > state.maximum:
            state.maximum = float(band[i])
            state.incident = rows[i].copy()
            state.location = positions[i].copy()
            state.primary = primary[i].copy()
            if produced is not None:
                state.produced = produced[i].copy()

    def report(self, member: int = 1) -> dict[str, Any]:
        state = self.peaks[member]
        result = _product(self.x, self.edges, state.primary, state.produced, peak=True)
        result["envelope_per_cm2_s_mev"] = state.envelope.tolist()
        result["mjd"] = None if state.location is None else float(state.location[0])
        result["geo_km"] = None if state.location is None else state.location[1:].tolist()
        result["incident_at_peak_per_cm2_s_mev"] = (
            None if state.incident is None else state.incident.tolist()
        )
        source = state.incident if state.incident is not None else np.zeros(len(KNOTS[self.name]))
        return self._with_diagnostics(result, source, peak=True)

    def fluence(self, values: Array) -> dict[str, Any]:
        # As in the direct operator, use the support of the accumulated
        # fluence, not the potentially different supports of individual rows.
        primary, produced = self._apply(values[None, :])
        result = _product(
            self.x, self.edges, primary[0], None if produced is None else produced[0], peak=False
        )
        return self._with_diagnostics(result, values, peak=False)

    def _with_diagnostics(
        self, result: dict[str, Any], values: Array, *, peak: bool
    ) -> dict[str, Any]:
        source = incident_spectrum(self.name, values, peak=peak, seconds=self.seconds)
        reasons = list(_primary(self.tables, self.depth, source).incomplete_reasons)
        if self.secondary is not None:
            result["depth_budget_exceeded"] = self.secondary.partition.budget_exceeded
            reasons.extend(
                (
                    secondary.PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
                    secondary.PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON,
                    secondary.PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
                    secondary.PROTON_AL_SECONDARY_DEPTH_ACCURACY_REASON,
                    "AP9 secondary midpoint response: incident quadrature not certified.",
                )
            )
            if self.secondary.partition.budget_exceeded:
                reasons.extend(
                    (
                        secondary.PROTON_AL_SECONDARY_DEPTH_CROSSING_QUADRATURE_REASON,
                        secondary.PROTON_AL_SECONDARY_PARTITION_BUDGET_REASON,
                    )
                )
        result["incomplete_reasons"] = reasons
        return result


def _product(
    x: tuple[float, ...], edges: Array, primary: Array, produced: Array | None, *, peak: bool
) -> dict[str, Any]:
    total = primary if produced is None else primary + produced
    integral = float(total @ np.diff(edges))
    if not np.isfinite(integral) or np.any(total < 0):
        raise ValueError("Invalid transmitted IRENE spectrum.")
    result: dict[str, Any] = {
        "energy_mev": x,
        "bin_edges_mev": edges.tolist(),
        "bin_average_unit": "1/(cm2 s MeV)" if peak else "1/(cm2 MeV)",
        "total": total.tolist(),
        "flux_per_cm2_s" if peak else "fluence_per_cm2": integral,
    }
    if produced is not None:
        result["primary_survived"] = primary.tolist()
        result["secondary"] = produced.tolist()
    return result


def _cumulative(
    tables: ShieldingNormativeTables, depth: float, source: Spectrum1D
) -> dict[str, Any]:
    produced = None
    if source.particle is Particle.PROTON:
        proton = calculate_erb_proton_shielding_spectrum(
            spectrum=source, tables=tables, thickness_g_cm2=depth
        )
        primary = proton.primary_survived
        produced = np.asarray(proton.secondary.y)
        reasons = proton.total.incomplete_reasons
    else:
        primary = _primary(tables, depth, source)
        reasons = primary.incomplete_reasons
    if primary.bin_edges is None:
        raise ValueError("Expected bins after aluminium.")
    result = _product(
        primary.x, np.asarray(primary.bin_edges), np.asarray(primary.y), produced, peak=False
    )
    result["incomplete_reasons"] = reasons
    return result


class ScenarioShields:
    """One local calculation: retain transfer maps and maxima, not the mission history."""

    def __init__(
        self,
        depths: tuple[float, ...],
        *,
        peak: bool,
        seconds: float,
        ensemble: bool = False,
        pool: Executor | None = None,
    ):
        self.depths = depths
        self.pool = pool
        self.peak = peak
        self.seconds = seconds
        self.tables = load_normative_shielding_tables(include_hze=False)
        self.operators = (
            {
                (d, s): _Transfer(s, d, self.tables, seconds, peak=peak, pool=pool)
                for d in depths
                for s in KNOTS
            }
            if peak or ensemble
            else {}
        )

    def observe(self, name: str, rows: Array, positions: Array, member: int = 1) -> None:
        for d in self.depths:
            self.operators[d, name].observe(rows, positions, member)

    def report(self, values: dict[str, Array], member: int = 1) -> dict[str, Any]:
        sources = (
            {}
            if self.operators
            else {
                s: incident_spectrum(s, values[s], peak=False, seconds=self.seconds) for s in KNOTS
            }
        )
        # A standalone fluence uses the direct operator rather than the
        # ensemble matrix. Each proton layer is a complete independent job.
        direct = {}
        if sources and self.pool is not None and len(self.depths) > 1:
            direct = {
                d: self.pool.submit(_cumulative, self.tables, d, sources["AP9"])
                for d in self.depths
            }

        def result(d: float, s: str) -> dict[str, Any]:
            if self.peak:
                return self.operators[d, s].report(member)
            if self.operators:
                return self.operators[d, s].fluence(values[s])
            if direct and s == "AP9":
                return direct[d].result()
            return _cumulative(self.tables, d, sources[s])

        return {
            "geometry": "centered_spherical_aluminium_shell",
            "AP9_transport": "primary with nonelastic survival + secondaries within tabulated support; midpoint quadrature not certified",
            "AE9_transport": "primary only; no bremsstrahlung or secondary particles",
            "total_definition": (
                "simultaneous spectrum at maximum transmitted full-band flux per species and thickness; envelope is separate"
                if self.peak
                else "transmitted mission fluence"
            ),
            "layers": [
                {
                    "al_g_cm2": d,
                    **{s: result(d, s) for s in KNOTS},
                }
                for d in self.depths
            ],
        }
