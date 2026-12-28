"""Bounded whole-domain CATIMA primary transport, never a SRIM/CATIMA splice.

Al path increments integrate total stopping on a declared piecewise-loglog
curve. The first positive energy supplies a coordinate origin, not a physical
range to rest. The radiative activation at 50000 MeV/source A has two explicit
limits at the same coordinate, not an artificial one-ULP range interval.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import expm1, fsum, inf, isfinite, log, log1p, nextafter

from radar.core.spectra import ShieldingDescriptor, Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum
from radar.core.types import (
    AngularBasis, AssessmentMode, Particle, RadiationSource, SpectrumAxisKind,
    SpectrumCompleteness, SpectrumLocation, SpectrumOrdinateBasis, SpectrumQuantity,
)
from radar.core.units import Unit
from radar.shielding.primary_transport import (
    PrimaryTransportLedger, _finite, _grid, _source_integral, _source_support,
)

RADIATIVE_BOUNDARY = 50000.
LOWER_ENERGY = .01
UPPER_ENERGY = 100000.
_REASON = (
    "CATIMA primary transport is diagnostic: stopping model and low-energy range origin "
    "are unqualified; no nuclear-reaction attenuation or fragmentation."
)


@dataclass(frozen=True)
class CatimaStoppingRow:
    """One whole-ion stopping node, with no imported or invented range value."""

    z: int
    mass_parameter_u: float
    material_z: int
    energy_mev_per_nucleon: float
    stopping_electronic_mev_cm2_g: float
    stopping_nuclear_mev_cm2_g: float
    stopping_radiative_mev_cm2_g: float

    def __post_init__(self) -> None:
        if type(self.z) is not int or not 2 <= self.z <= 92:
            raise ValueError("CATIMA HZE charge must be an integer in 2..92.")
        if type(self.material_z) is not int or self.material_z not in (13, 14):
            raise ValueError("CATIMA target must be Al13 or Si14.")
        for name in ("mass_parameter_u", "energy_mev_per_nucleon",
                     "stopping_electronic_mev_cm2_g"):
            _finite(getattr(self, name), name, positive=True)
        if self.mass_parameter_u < self.z:
            raise ValueError("Literal source mass must be at least Z.")
        for name in ("stopping_nuclear_mev_cm2_g", "stopping_radiative_mev_cm2_g"):
            _finite(getattr(self, name), name)
        _finite(self.stopping_total_mev_cm2_g, "total stopping", positive=True)
        if self.energy_mev_per_nucleon <= RADIATIVE_BOUNDARY and self.stopping_radiative_mev_cm2_g:
            raise ValueError("Radiative stopping must be zero at and below 50000 MeV/source A.")

    @property
    def stopping_total_mev_cm2_g(self) -> float:
        return (self.stopping_electronic_mev_cm2_g + self.stopping_nuclear_mev_cm2_g
                + self.stopping_radiative_mev_cm2_g)

    @property
    def let_electronic_mev_cm2_mg(self) -> float:
        return self.stopping_electronic_mev_cm2_g / 1000.


def _log_ratio(top: float, bottom: float) -> float:
    relative = (top-bottom) / bottom
    return log1p(relative) if isfinite(relative) and relative > -1 else log(top)-log(bottom)


@dataclass(frozen=True)
class _PathRange:
    energy: tuple[float, ...]
    left: tuple[float, ...]
    right: tuple[float, ...]
    mass: float
    one_minus_power: tuple[float, ...] = field(init=False)
    ranges: tuple[float, ...] = field(init=False)

    def __post_init__(self) -> None:
        _grid(self.energy, "Al segment energy")
        _finite(self.mass, "source mass", positive=True)
        if (not isinstance(self.left, tuple) or not isinstance(self.right, tuple)
                or len(self.left) != len(self.energy)-1 or len(self.right) != len(self.left)):
            raise ValueError("Every Al segment needs exactly two one-sided stopping values.")
        for value in (*self.left, *self.right):
            _finite(value, "segment stopping", positive=True)
        powers, increments, ranges = [], [], [0.]
        for e0, e1, s0, s1 in zip(self.energy, self.energy[1:], self.left, self.right):
            h = _log_ratio(e1, e0)
            k = 1 - _log_ratio(s1, s0) / h
            u = k*h
            try:
                increment = self.mass*e0/s0*h*(expm1(u)/u if u else 1.)
                _finite(increment, "anchored range increment", positive=True)
                increments.append(increment)
                coordinate = fsum(increments)
            except (OverflowError, ZeroDivisionError) as exc:
                raise ValueError("Al range increment is not representable.") from exc
            if not isfinite(coordinate) or coordinate <= ranges[-1]:
                raise ValueError("Al range increment is not representable; no epsilon repair.")
            powers.append(k)
            ranges.append(coordinate)
        object.__setattr__(self, "one_minus_power", tuple(powers))
        object.__setattr__(self, "ranges", tuple(ranges))

    def at(self, energy: float) -> float:
        _finite(energy, "Al energy", positive=True)
        if not self.energy[0] <= energy <= self.energy[-1]:
            raise ValueError("Energy is outside CATIMA Al support; no extrapolation.")
        index = bisect_right(self.energy, energy)-1
        if energy == self.energy[index]:
            return self.ranges[index]
        h = _log_ratio(energy, self.energy[index])
        u = self.one_minus_power[index]*h
        try:
            result = (self.ranges[index] + self.mass*self.energy[index]/self.left[index]
                      * h * (expm1(u)/u if u else 1.))
        except OverflowError as exc:
            raise ValueError("Al range coordinate is not representable.") from exc
        if not isfinite(result) or not self.ranges[index] <= result <= self.ranges[index+1]:
            raise ValueError("Al range coordinate escaped its stopping segment.")
        return result

    def invert(self, coordinate: float) -> float:
        _finite(coordinate, "Al path coordinate")
        if coordinate > self.ranges[-1]:
            raise ValueError("Path coordinate is outside CATIMA Al support; no extrapolation.")
        index = bisect_right(self.ranges, coordinate)-1
        e0 = self.energy[index]
        if coordinate == self.ranges[index]:
            return e0
        scaled = (coordinate-self.ranges[index])*self.left[index]/(self.mass*e0)
        u = self.one_minus_power[index]*scaled
        try:
            result = e0 + e0*expm1(scaled*(log1p(u)/u if u else 1.))
        except (OverflowError, ValueError) as exc:
            raise ValueError("Al inverse coordinate is not representable.") from exc
        if not isfinite(result) or not e0 <= result <= self.energy[index+1]:
            raise ValueError("Al inverse escaped its stopping segment.")
        return result


@dataclass(frozen=True)
class CatimaIonStoppingTable:
    rows: tuple[CatimaStoppingRow, ...] = field(repr=False)
    right_limit_al: CatimaStoppingRow = field(repr=False)
    dataset_ref: str
    z: int = field(init=False)
    mass_parameter_u: float = field(init=False)
    al_energy: tuple[float, ...] = field(init=False)
    si_energy: tuple[float, ...] = field(init=False)
    si_electronic_let: tuple[float, ...] = field(init=False)
    _al_path: _PathRange = field(init=False, repr=False)
    mass_policy: str = field(default="literal_source_A_numeric_transport_mass", init=False)
    normative_export_allowed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.rows, tuple) or not self.rows
                or any(type(row) is not CatimaStoppingRow for row in self.rows)
                or type(self.right_limit_al) is not CatimaStoppingRow):
            raise ValueError("Typed immutable CATIMA rows and an Al right-limit record are required.")
        if not isinstance(self.dataset_ref, str) or not self.dataset_ref.strip():
            raise ValueError("Explicit CATIMA dataset provenance is required.")
        for row in (*self.rows, self.right_limit_al):
            row.__post_init__()
        identities = {(row.z, row.mass_parameter_u) for row in self.rows}
        if len(identities) != 1 or {row.material_z for row in self.rows} != {13, 14}:
            raise ValueError("Exactly one literal projectile and both Al/Si materials are required.")
        z, mass = next(iter(identities))
        al = tuple(row for row in self.rows if row.material_z == 13)
        si = tuple(row for row in self.rows if row.material_z == 14)
        energies = tuple(row.energy_mev_per_nucleon for row in al)
        si_energy = tuple(row.energy_mev_per_nucleon for row in si)
        _grid(energies, "CATIMA Al energy")
        _grid(si_energy, "CATIMA Si energy")
        if (si_energy != energies or energies[0] != LOWER_ENERGY or energies[-1] != UPPER_ENERGY
                or RADIATIVE_BOUNDARY not in energies):
            raise ValueError("Matched Al/Si 0.01..100000 grids including 50000 are required.")
        if any(guard in energies for guard in (nextafter(RADIATIVE_BOUNDARY, -inf),
                                               nextafter(RADIATIVE_BOUNDARY, inf))):
            raise ValueError("One-sided guards are limits, not extra canonical energy segments.")
        guard = self.right_limit_al
        if ((guard.z, guard.mass_parameter_u, guard.material_z) != (z, mass, 13)
                or guard.energy_mev_per_nucleon != nextafter(RADIATIVE_BOUNDARY, inf)):
            raise ValueError("Al right limit must match Z/A at nextafter(50000,+inf).")
        total = tuple(row.stopping_total_mev_cm2_g for row in al)
        left = list(total[:-1])
        left[energies.index(RADIATIVE_BOUNDARY)] = guard.stopping_total_mev_cm2_g
        path = _PathRange(energies, tuple(left), total[1:], mass)
        for name, value in (("z", z), ("mass_parameter_u", mass), ("al_energy", energies),
                            ("si_energy", si_energy), ("_al_path", path),
                            ("si_electronic_let", tuple(row.let_electronic_mev_cm2_mg for row in si))):
            object.__setattr__(self, name, value)

    @classmethod
    def from_rows(cls, rows: Sequence[CatimaStoppingRow], *, right_limit_al: CatimaStoppingRow,
                  dataset_ref: str) -> CatimaIonStoppingTable:
        return cls(tuple(rows), right_limit_al, dataset_ref)

    def range_at_energy(self, energy_mev_per_nucleon: float) -> float:
        return self._al_path.at(energy_mev_per_nucleon)

    def energy_at_range(self, anchored_range_g_cm2: float) -> float:
        return self._al_path.invert(anchored_range_g_cm2)

    @property
    def max_anchored_range_g_cm2(self) -> float:
        return self._al_path.ranges[-1]


@dataclass(frozen=True)
class CatimaPrimaryTransport:
    source: Spectrum1D
    table: CatimaIonStoppingTable
    thickness_g_cm2: float
    spectrum: Spectrum1D
    ledger: PrimaryTransportLedger
    exit_support: tuple[float, float] | None
    _incident_support: tuple[float, float] | None = field(repr=False)
    normative_export_allowed: bool = field(default=False, init=False)
    _preimage_cache: dict[float, float] = field(default_factory=dict, init=False, repr=False, compare=False)
    _cell_counts: tuple[float, ...] = field(default=(), init=False, repr=False, compare=False)

    def _incident_energy(self, energy: float, coordinate: float) -> float:
        """Inverse CSDA map at a strictly interior exit energy."""
        assert self._incident_support is not None
        value = self.table.energy_at_range(coordinate + self.thickness_g_cm2)
        if not self._incident_support[0] <= value <= self._incident_support[1] or value <= energy:
            raise ValueError("Interior preimage escaped support or erased positive shield loss.")
        return value

    def _canonical_counts(self) -> tuple[float, ...]:
        """Project adjacent Al cells using each tabulated range exactly once."""
        energies = self.table.al_energy
        if self.exit_support is None:
            return (0.,) * (len(energies) - 1)
        assert self._incident_support is not None
        low, high = self.exit_support
        left, last = self._incident_support
        counts = [0.] * (len(energies) - 1)
        ranges = self.table._al_path.ranges
        for i in range(bisect_right(energies, low), len(energies)):
            energy = energies[i]
            # Use the exact source endpoints instead of round-tripping them.
            right = last if energy >= high else self._incident_energy(energy, ranges[i])
            counts[i - 1] = _source_integral(self.source, left, right)
            if energy >= high:
                break
            left = right
        return tuple(counts)

    def integral_on_exit(self, lower: float, upper: float) -> float:
        _finite(lower, "exit lower bound")
        _finite(upper, "exit upper bound")
        if upper < lower:
            raise ValueError("Exit bounds must be ordered.")
        if self.exit_support is None:
            return 0.
        if self._cell_counts:
            # Reuse the pre-division count, never density * width. A partial cell
            # still needs the actual inverse map and the original source.
            edges = self.table.al_energy
            i = bisect_right(edges, lower) - 1
            if 0 <= i < len(self._cell_counts) and lower == edges[i] and upper == edges[i + 1]:
                return self._cell_counts[i]
        lo, hi = max(lower, self.exit_support[0]), min(upper, self.exit_support[1])
        if lo >= hi:
            return 0.
        if self.thickness_g_cm2 == 0:
            return _source_integral(self.source, lo, hi)
        assert self._incident_support is not None

        def incident(energy: float) -> float:
            assert self._incident_support is not None and self.exit_support is not None
            if energy == self.exit_support[0]:
                return self._incident_support[0]
            if energy == self.exit_support[1]:
                return self._incident_support[1]
            if energy not in self._preimage_cache:
                self._preimage_cache[energy] = self._incident_energy(energy, self.table.range_at_energy(energy))
            return self._preimage_cache[energy]

        return _source_integral(self.source, incident(lo), incident(hi))


def _validate_source(source: Spectrum1D, table: CatimaIonStoppingTable, mass: float) -> None:
    _finite(mass, "declared literal source mass", positive=True)
    if mass != table.mass_parameter_u:
        raise ValueError("Exact source/table masses must match; isotope rounding is forbidden.")
    if (not isinstance(source, Spectrum1D) or source.particle is not Particle.HZE
            or source.species is None or source.species.is_aggregate
            or source.species.atomic_number != table.z
            or source.source not in (RadiationSource.GCR, RadiationSource.SEP)
            or source.axis_kind is not SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON
            or source.x_unit is not Unit.MEV_PER_NUCLEON
            or source.angular_basis is not AngularBasis.OMNIDIRECTIONAL_4PI
            or source.location not in (SpectrumLocation.ON_ORBIT, SpectrumLocation.OUTSIDE_MAGNETOSPHERE)
            or source.shielding is not None):
        raise ValueError("An individual unshielded omnidirectional GCR/SEP HZE source is required.")
    if source.assessment_mode is AssessmentMode.PEAK:
        if source.quantity not in (SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
                                   SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX):
            raise ValueError("PEAK requires peak/maximum differential flux.")
    elif source.assessment_mode is not AssessmentMode.CUMULATIVE or source.quantity is not SpectrumQuantity.DIFFERENTIAL_FLUENCE:
        raise ValueError("Explicit PEAK flux or CUMULATIVE fluence is required.")
    violations = tuple(value for value in source.production_contract_violations()
                       if value != "incomplete spectra cannot be released as production results")
    if violations:
        raise ValueError(f"Invalid source spectrum contract: {violations}")
    if source.ordinate_basis not in (SpectrumOrdinateBasis.POINT_SAMPLE, SpectrumOrdinateBasis.BIN_AVERAGE):
        raise ValueError("Unsupported source ordinate convention.")
    nodes = source.bin_edges if source.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE else source.x
    assert nodes is not None
    _grid(nodes, "source support")
    for value in source.y:
        _finite(value, "source ordinate")
    masses = [float(value) for step in source.transformation_chain for key, value in step.parameters
              if key == "source_tabulated_mass_parameter"]
    if not masses or any(not isfinite(value) or value != mass for value in masses):
        raise ValueError("A consistent explicit literal source mass trace is required.")


def transport_catima_primary(
    source: Spectrum1D, table: CatimaIonStoppingTable, thickness_g_cm2: float, *,
    source_mass_parameter_u: float, output_edges: tuple[float, ...] | None = None,
) -> CatimaPrimaryTransport:
    """Finite-source primary CSDA transport with no implicit model join or tails."""
    if type(table) is not CatimaIonStoppingTable:
        raise ValueError("A typed CATIMA stopping table is required.")
    _validate_source(source, table, source_mass_parameter_u)
    _finite(thickness_g_cm2, "Al thickness")
    if thickness_g_cm2 == 0 and output_edges is not None:
        raise ValueError("Zero shielding preserves the exact source identity; no rebinning.")
    edges = table.al_energy if output_edges is None else output_edges
    if output_edges is not None:
        _grid(edges, "output energy edges")
    s0, s1 = _source_support(source)
    total = _source_integral(source, s0, s1)
    incident_support: tuple[float, float] | None = None
    exit_support: tuple[float, float] | None = None
    outside = unresolved = supported = 0.
    if thickness_g_cm2 == 0:
        incident_support = exit_support = (s0, s1)
        supported = total
    else:
        e0, e1 = table.al_energy[0], table.al_energy[-1]
        lo, hi = max(s0, e0), min(s1, e1)
        outside = fsum((_source_integral(source, s0, min(s1, e0)),
                        _source_integral(source, max(s0, e1), s1)))
        if lo < hi:
            if thickness_g_cm2 >= table.max_anchored_range_g_cm2:
                unresolved = _source_integral(source, lo, hi)
            else:
                threshold = table.energy_at_range(thickness_g_cm2)
                start = max(lo, threshold)
                unresolved = _source_integral(source, lo, min(hi, start))
                if start < hi:
                    incident_support = (start, hi)
                    lower_exit = (e0 if start == threshold else
                                  table.energy_at_range(table.range_at_energy(start)-thickness_g_cm2))
                    upper_exit = table.energy_at_range(table.range_at_energy(hi)-thickness_g_cm2)
                    if (lower_exit >= upper_exit or upper_exit >= hi
                            or (start > threshold and lower_exit >= start)):
                        raise ValueError("Supported exit collapsed or positive loss is below float resolution.")
                    exit_support = (lower_exit, upper_exit)
                    supported = _source_integral(source, start, hi)
    provisional = PrimaryTransportLedger(total, supported, 0., 0., 0., outside, unresolved, 0.)
    measure = CatimaPrimaryTransport(source, table, thickness_g_cm2, source, provisional,
                                     exit_support, incident_support)
    canonical_counts: tuple[float, ...] = ()
    if thickness_g_cm2 == 0:
        represented, below, above = total, 0., 0.
        x, y, bin_edges, basis = source.x, source.y, source.bin_edges, source.ordinate_basis
    else:
        if edges == table.al_energy:
            counts = canonical_counts = measure._canonical_counts()
        else:
            counts = tuple(measure.integral_on_exit(a, b) for a, b in zip(edges, edges[1:]))
        represented = fsum(counts)
        below = measure.integral_on_exit(0., edges[0])
        above = (measure.integral_on_exit(edges[-1], max(edges[-1], exit_support[1]))
                 if exit_support is not None else 0.)
        x = tuple(a + (b-a)/2 for a, b in zip(edges, edges[1:]))
        y = tuple(count/(b-a) for count, a, b in zip(counts, edges, edges[1:]))
        bin_edges, basis = edges, SpectrumOrdinateBasis.BIN_AVERAGE
    for value in y:
        _finite(value, "output density")
    balance = fsum((represented, below, above, outside, unresolved, -total))
    if not isfinite(balance) or abs(balance) > 1e-10*total:
        raise ValueError("CATIMA finite-source particle ledger failed closure.")
    ledger = PrimaryTransportLedger(total, supported, represented, below, above, outside, unresolved, balance)
    reasons = [*source.incomplete_reasons, _REASON]
    if outside > 0:
        reasons.append("Source integral outside bounded CATIMA Al support is unresolved.")
    if unresolved > 0:
        reasons.append("Residual below the positive CATIMA anchor is unresolved, not proven stopped.")
    if below + above > 0:
        reasons.append("Supported CATIMA exits lie outside the requested energy display window.")
    spectrum = derive_spectrum(
        source, x=x, y=y, bin_edges=bin_edges, ordinate_basis=basis,
        model="catima_primary_al_anchored_csda", location=SpectrumLocation.BEHIND_SHIELD,
        shielding=ShieldingDescriptor("Al", thickness_g_cm2),
        additional_dataset_refs=(table.dataset_ref,), completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=tuple(dict.fromkeys(reasons)),
        transformation=TransformationStep("catima_primary_al_anchored_csda", "1", (
            ("dataset_ref", table.dataset_ref), ("mass_policy", table.mass_policy),
            ("mass_parameter_u", repr(table.mass_parameter_u)), ("thickness_g_cm2", repr(thickness_g_cm2)),
            ("range_interpolation", "analytic_integral_of_piecewise_loglog_total_stopping"),
            ("range_origin", "R_at_first_positive_energy_zero_offset_only"),
            ("al_stopping", "electronic_plus_elastic_nuclear_plus_radiative"),
            ("radiative_threshold_mev_per_source_a", "50000"),
            ("radiative_boundary_policy", "distinct_one_sided_limits_no_epsilon_range_interval"),
            ("source_point_policy", "piecewise_linear_density"),
            ("source_bin_average_policy", "piecewise_constant_density"),
            ("time_factor", "none"), ("angular_factor", "none"), ("density_factor", "none"),
            ("srim_splice", "none"), ("native_range_used", "false"),
            ("nuclear_reaction_attenuation", "not_included"), ("fragmentation", "not_included"),
            ("normative_export_allowed", "false"),
        )),
    )
    result = CatimaPrimaryTransport(source, table, thickness_g_cm2, spectrum, ledger,
                                    exit_support, incident_support)
    if canonical_counts:
        object.__setattr__(result, "_cell_counts", canonical_counts)
    return result
