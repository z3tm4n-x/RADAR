"""Replay five-year RADAR Mean products through Al, without invoking IRENE.

The maximum is the transport of the incident channel envelope. It is not a
maximum over simultaneous transported spectra. This check is diagnostic only.
"""

from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import replace
from functools import lru_cache
from math import isclose, isfinite
from typing import Any

import numpy as np

from radar.core.profiles import IRENE_DOCUMENT
from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationProductKind, SpectrumCompleteness, SpectrumQuantity
from radar.core.units import Unit
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene import IreneMissionErbModel, _transport_parameter
from radar.erb.irene_shielding import GRIDS, Array, _IncidentResponse, _primary
from radar.erb.model import _erb_spectrum
from radar.erb.shielding import (
    _linear_incident_bins,
    calculate_erb_proton_shielding_spectrum,
)
from radar.shielding.proton_incident_panels import _outside_reaction_support_at_every_depth
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables

SECONDS = 5 * ERB_SECONDS_PER_YEAR
DEPTHS = (0.0, 0.01, 0.1, 1.0, 3.0, 10.0)
Record = dict[str, Any]


def _sources(orbit_name: str, incident: Record) -> dict[str, Spectrum1D]:
    if orbit_name not in ("LEO", "GEO", "HEO"):
        raise ValueError("Expected LEO, GEO or HEO.")
    sources: dict[str, Spectrum1D] = {}
    for particle, name in ((Particle.PROTON, "AP9"), (Particle.ELECTRON, "AE9")):
        for peak in (True, False):
            kind = (
                RadiationProductKind.MAXIMUM_FLUX if peak else RadiationProductKind.MISSION_FLUENCE
            )
            label = f"{particle.value} {kind.value}"
            row = incident.get(label, {})
            unit = Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE
            if row.get("unit") != unit.value:
                raise ValueError(f"{label}: missing spectrum or invalid unit.")
            if tuple(row.get("x", ())) != GRIDS[name] or row.get("edges") is not None:
                raise ValueError(f"{label}: expected the full RADAR point grid in MeV.")
            source = _erb_spectrum(
                energies_mev=GRIDS[name],
                values=tuple(row.get("y", ())),
                quantity=(
                    SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
                    if peak
                    else SpectrumQuantity.DIFFERENTIAL_FLUENCE
                ),
                y_unit=unit,
                particle=particle,
                model=f"irene_mean_{orbit_name}",
                product_kind=kind,
                mission_seconds=SECONDS,
                version=IreneMissionErbModel.version,
                document_refs=(IRENE_DOCUMENT,),
                dataset_refs=(name + "V15_runtime_tables.mat",),
                transformation_name="irene_orbit_spectrum",
                completeness=SpectrumCompleteness.INCOMPLETE,
                incomplete_reasons=("IRENE Mean replay only; not a normative product.",),
                sampling_parameters=(
                    ("source_energy_interpolation", "piecewise_linear"),
                    _transport_parameter(particle),
                ),
            )
            integral = source.integral_conserved()
            if not isfinite(integral) or not isclose(
                integral, row.get("integral", -1.0), rel_tol=1e-10
            ):
                raise ValueError(f"{label}: inconsistent incident integral.")
            if not peak:
                maximum = sources[f"{particle.value} maximum_flux"]
                if any(
                    f > m * SECONDS * (1 + 1e-12) for f, m in zip(source.y, maximum.y, strict=True)
                ):
                    raise ValueError(f"{label}: fluence exceeds maximum times five years.")
            sources[label] = source
    return sources


@lru_cache(maxsize=1)
def _tables() -> ShieldingNormativeTables:
    return load_normative_shielding_tables(include_hze=False)


@lru_cache(maxsize=len(DEPTHS))
def _kernel(depth: float, edges: tuple[float, ...]) -> tuple[_IncidentResponse, dict[float, Array]]:
    # One immutable set of tables for this process and one response per
    # depth/exit grid/entrance energy, never per intensity or orbital case.
    return _IncidentResponse(_tables(), depth, np.asarray(edges)), {}


def _transmit(source: Spectrum1D, depth: float, pool: Executor | None) -> Spectrum1D:
    if source.particle is Particle.ELECTRON:
        return _primary(_tables(), depth, source)
    if depth == 0:
        return calculate_erb_proton_shielding_spectrum(
            spectrum=source, tables=_tables(), thickness_g_cm2=depth
        ).total

    # The peak envelope is generally NOT piecewise linear on the smaller
    # AP9 database grid. Use the actual RADAR samples for both operations.
    primary = _primary(_tables(), depth, source)
    panels = _linear_incident_bins(source)
    edges = primary.bin_edges
    bounds = panels.bin_edges
    if edges is None or bounds is None:
        raise ValueError("Missing AP9 entrance or exit bin edges.")
    tables = _tables()
    support = tables.secondary_proton_kernel.incident_energy_support
    if support is None:
        raise ValueError("Missing secondary proton reaction domain.")
    active = []
    for i, energy in enumerate(panels.x):
        count = panels.y[i] * (bounds[i + 1] - bounds[i])
        if not count or _outside_reaction_support_at_every_depth(
            energy, depth, tables.proton_al_range, support.maximum_mev
        ):
            continue
        active.append((energy, count))
    if not active:
        return primary
    response, cache = _kernel(depth, edges)
    missing = [e for e, _ in active if e not in cache]
    if pool is not None and len(missing) >= 4:
        results = pool.map(response, missing, chunksize=max(1, len(missing) // 32))
    else:
        results = map(response, missing)
    cache.update(zip(missing, results, strict=True))
    produced = np.zeros(len(primary.x))
    for energy, count in active:
        produced += cache[energy] * count
    return replace(primary, y=tuple((primary.y + produced / np.diff(edges)).tolist()))


def _record(source: Spectrum1D, result: Spectrum1D, depth: float) -> Record:
    if (
        source.particle,
        source.x_unit,
        source.y_unit,
        source.assessment_mode,
        source.mission_duration_s,
    ) != (
        result.particle,
        result.x_unit,
        result.y_unit,
        result.assessment_mode,
        result.mission_duration_s,
    ):
        raise ValueError("Transport changed particle, units or time basis.")
    if depth == 0 and (source.x != result.x or source.y != result.y or result.bin_edges):
        raise ValueError("Non-identity transport at zero Al.")
    if depth > 0 and result.bin_edges is None:
        raise ValueError("Missing output bins behind Al.")
    integral = result.integral_conserved()
    if not isfinite(integral):
        raise ValueError("Non-finite integral behind Al.")
    data: Record = dict(
        x=list(result.x), y=list(result.y), unit=result.y_unit.value, integral=integral
    )
    if result.bin_edges is not None:
        data["edges"] = list(result.bin_edges)
    return data


def transport(orbit_name: str, incident: Record, *, pool: Executor | None = None) -> Record:
    """Transport four five-year products. The caller verifies the time metadata."""
    sources = _sources(orbit_name, incident)
    for source in sources.values():
        table = (
            _tables().proton_al_range
            if source.particle is Particle.PROTON
            else _tables().electron_al_range
        )
        if table is None or not (
            table.energy_mev[0] <= source.x[0] and source.x[-1] <= table.energy_mev[-1]
        ):
            raise ValueError("Incident grid outside the Al range table.")
    return {
        f"{d:g}": {
            label: _record(source, _transmit(source, d, pool), d)
            for label, source in sources.items()
        }
        for d in DEPTHS
    }
