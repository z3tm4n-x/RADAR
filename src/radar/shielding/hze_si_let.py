"""HZE LET spectrum construction in silicon."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping

from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import (
    LetSpectrumRole,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.shielding.point_let import map_point_source_to_let, point_let_image_range

HZE_SI_LET_MODEL = "hze_si_let_histogram"
GCR_ZERO_AL_POINT_LET_MODEL = "gcr_zero_al_point_to_si_let"
HZE_SI_LET_MASS_NUMBER_MISMATCH_REASON_PREFIX = "HZE Si LET ion mass mismatch"

_REQUIRED_COLUMNS = {
    "z",
    "symbol",
    "mass_number",
    "mass_to_charge",
    "energy_mev_per_nucleon",
    "let_electronic_mev_cm2_mg",
    "let_nuclear_mev_cm2_mg",
    "let_total_mev_cm2_mg",
}

_FLUENCE_QUANTITIES = (SpectrumQuantity.DIFFERENTIAL_FLUENCE,)
_FLUX_QUANTITIES = (
    SpectrumQuantity.DIFFERENTIAL_FLUX,
    SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
    SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
    SpectrumQuantity.MEAN_DIFFERENTIAL_FLUX,
)


@dataclass(frozen=True)
class HzeSiLetTable:
    """Silicon LET table for one HZE ion."""

    z: int
    symbol: str
    mass_number: float
    mass_to_charge: float
    energy_mev_per_nucleon: tuple[float, ...]
    let_total_mev_cm2_mg: tuple[float, ...]
    let_electronic_mev_cm2_mg: tuple[float, ...]
    let_nuclear_mev_cm2_mg: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.energy_mev_per_nucleon)

        if self.z < 2:
            msg = "HZE Si LET table ion charge Z must be at least 2."
            raise ValueError(msg)

        if not self.symbol:
            msg = "HZE Si LET table ion symbol must not be empty."
            raise ValueError(msg)

        if self.mass_number <= 0.0:
            msg = "HZE Si LET table mass number must be positive."
            raise ValueError(msg)

        if self.mass_to_charge <= 0.0:
            msg = "HZE Si LET table A/Z must be positive."
            raise ValueError(msg)

        if n < 2:
            msg = "HZE Si LET table must contain at least two points."
            raise ValueError(msg)

        for values, name in (
            (self.let_total_mev_cm2_mg, "total LET"),
            (self.let_electronic_mev_cm2_mg, "electronic LET"),
            (self.let_nuclear_mev_cm2_mg, "nuclear LET"),
        ):
            if len(values) != n:
                msg = f"HZE Si {name} array must match energy array length."
                raise ValueError(msg)

        _validate_positive_increasing(self.energy_mev_per_nucleon, "energy")
        _validate_positive(self.let_total_mev_cm2_mg, "total LET")
        _validate_nonnegative(self.let_electronic_mev_cm2_mg, "electronic LET")
        _validate_nonnegative(self.let_nuclear_mev_cm2_mg, "nuclear LET")

    def total_let_at_energy(self, energy_mev_per_nucleon: float) -> float:
        """Return total LET in MeV cm²/mg at ion kinetic energy per nucleon."""

        return _interpolate_strict(
            x=energy_mev_per_nucleon,
            xp=self.energy_mev_per_nucleon,
            fp=self.let_total_mev_cm2_mg,
            quantity="HZE Si total LET",
        )


def _validate_finite(values: tuple[float, ...], name: str) -> None:
    if any(not isfinite(value) for value in values):
        msg = f"HZE Si LET table {name} values must be finite."
        raise ValueError(msg)


def _validate_positive(values: tuple[float, ...], name: str) -> None:
    _validate_finite(values, name)

    if any(value <= 0.0 for value in values):
        msg = f"HZE Si LET table {name} values must be positive."
        raise ValueError(msg)


def _validate_nonnegative(values: tuple[float, ...], name: str) -> None:
    _validate_finite(values, name)

    if any(value < 0.0 for value in values):
        msg = f"HZE Si LET table {name} values must be non-negative."
        raise ValueError(msg)


def _validate_positive_increasing(values: tuple[float, ...], name: str) -> None:
    _validate_positive(values, name)

    if any(right <= left for left, right in zip(values, values[1:])):
        msg = f"HZE Si LET table {name} values must be strictly increasing."
        raise ValueError(msg)


def _interpolate_strict(
    *,
    x: float,
    xp: tuple[float, ...],
    fp: tuple[float, ...],
    quantity: str,
) -> float:
    if not isfinite(x):
        msg = f"{quantity} interpolation coordinate must be finite."
        raise ValueError(msg)

    if x < xp[0] or x > xp[-1]:
        msg = f"{quantity} interpolation coordinate is outside the tabulated range."
        raise ValueError(msg)

    if x == xp[0]:
        return fp[0]

    if x == xp[-1]:
        return fp[-1]

    for index in range(len(xp) - 1):
        left_x = xp[index]
        right_x = xp[index + 1]

        if left_x <= x <= right_x:
            fraction = (x - left_x) / (right_x - left_x)
            return fp[index] + fraction * (fp[index + 1] - fp[index])

    msg = f"Could not interpolate {quantity}."
    raise ValueError(msg)


def _log_edges_from_centers(centers: tuple[float, ...]) -> tuple[float, ...]:
    if len(centers) < 2:
        msg = "At least two centers are required to build logarithmic edges."
        raise ValueError(msg)

    if any(center <= 0.0 for center in centers):
        msg = "Logarithmic centers must be positive."
        raise ValueError(msg)

    if any(right <= left for left, right in zip(centers, centers[1:])):
        msg = "Logarithmic centers must be strictly increasing."
        raise ValueError(msg)

    log_centers = tuple(log(center) for center in centers)
    edges: list[float] = [0.0] * (len(centers) + 1)

    for index in range(1, len(centers)):
        edges[index] = exp(0.5 * (log_centers[index - 1] + log_centers[index]))

    edges[0] = exp(log_centers[0] - 0.5 * (log_centers[1] - log_centers[0]))
    edges[-1] = exp(log_centers[-1] + 0.5 * (log_centers[-1] - log_centers[-2]))

    return tuple(edges)


def _default_let_centers(let_values: tuple[float, ...]) -> tuple[float, ...]:
    return _grid_between(min(let_values), max(let_values), len(let_values))


def _grid_between(min_let: float, max_let: float, n: int) -> tuple[float, ...]:
    if min_let <= 0.0:
        msg = "LET values must be positive."
        raise ValueError(msg)

    if min_let == max_let:
        return (min_let / 2.0, min_let, min_let * 2.0)

    log_min = log(min_let)
    log_max = log(max_let)

    return tuple(exp(log_min + (log_max - log_min) * index / (n - 1)) for index in range(n))


def is_gcr_zero_al_point_input(spectrum: Spectrum1D) -> bool:
    """Only the identified zero-Al point-sampled GCR ion path uses this operator."""
    return (
        spectrum.source is RadiationSource.GCR and spectrum.particle is Particle.HZE
        and spectrum.location is SpectrumLocation.BEHIND_SHIELD
        and spectrum.shielding is not None and spectrum.shielding.material == "aluminium"
        and spectrum.shielding.areal_density_g_cm2 == 0.0
        and spectrum.ordinate_basis is SpectrumOrdinateBasis.POINT_SAMPLE
    )


def zero_al_point_let_centers(spectrum: Spectrum1D, table: HzeSiLetTable) -> tuple[float, ...]:
    """Cover the image of the common energy interval, including interior Si extrema."""
    image = point_let_image_range(energy=spectrum.x, table_energy=table.energy_mev_per_nucleon,
                                  table_let=table.let_total_mev_cm2_mg)
    if image is None:
        # A display axis for the explicitly empty, incomplete result; not extrapolation.
        image = min(table.let_total_mev_cm2_mg), max(table.let_total_mev_cm2_mg)
        count = len(table.energy_mev_per_nucleon)
    else:
        low, high = table.energy_mev_per_nucleon[0], table.energy_mev_per_nucleon[-1]
        count = max(2, sum(low <= e <= high for e in spectrum.x))
    centers = _grid_between(*image, count)
    if all(a < b for a, b in zip(centers, centers[1:])):
        edges = _log_edges_from_centers(centers)
        if (edges[0] <= image[0] <= image[1] <= edges[-1]
                and all(left < c < right for left, c, right in zip(edges, centers, edges[1:]))):
            return centers
    # A nearly constant tabulated LET may span fewer floating-point numbers
    # than the requested bins. Widen only the automatic display grid; the
    # physical L(E) and its true preimages remain unchanged.
    return (image[0] / 2.0, image[0], image[1] * 2.0)


def _locate_bin(value: float, edges: tuple[float, ...]) -> int | None:
    if value < edges[0] or value > edges[-1]:
        return None

    if value == edges[-1]:
        return len(edges) - 2

    for index in range(len(edges) - 1):
        if edges[index] <= value < edges[index + 1]:
            return index

    return None


def _output_quantity_and_unit(quantity: SpectrumQuantity) -> tuple[SpectrumQuantity, Unit]:
    if quantity in _FLUENCE_QUANTITIES:
        return SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE, Unit.DIFFERENTIAL_LET_FLUENCE

    if quantity in _FLUX_QUANTITIES:
        return SpectrumQuantity.LET_DIFFERENTIAL_FLUX, Unit.DIFFERENTIAL_LET_FLUX

    msg = "HZE LET conversion requires an energy fluence or flux spectrum."
    raise ValueError(msg)


def hze_energy_spectrum_to_let_spectrum(
    *,
    spectrum: Spectrum1D,
    table: HzeSiLetTable,
    let_centers: tuple[float, ...] | None = None,
    model: str | None = None,
) -> Spectrum1D:
    """Convert shielded HZE energy spectrum to a LET spectrum in silicon."""

    if spectrum.source not in (RadiationSource.SEP, RadiationSource.GCR):
        msg = "HZE LET conversion supports SEP and GCR spectra only."
        raise ValueError(msg)

    if spectrum.particle is not Particle.HZE:
        msg = "HZE LET conversion requires an HZE spectrum."
        raise ValueError(msg)

    allowed_x_units: tuple[Unit, ...]
    if spectrum.axis_kind is None:
        allowed_x_units = (Unit.MEV, Unit.MEV_PER_NUCLEON)
    else:
        allowed_x_units = (Unit.MEV_PER_NUCLEON,)
        if spectrum.axis_kind is not SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON:
            msg = "Typed HZE LET conversion requires a kinetic-energy-per-nucleon axis."
            raise ValueError(msg)

    if spectrum.x_unit not in allowed_x_units:
        msg = "HZE LET conversion requires MeV/nucleon."
        raise ValueError(msg)

    species = spectrum.species
    mass_number_mismatch_reason: str | None = None
    if species is None:
        if spectrum.axis_kind is not None:
            msg = "Typed HZE LET conversion requires explicit ion species metadata."
            raise ValueError(msg)
    else:
        expected_mass_number = int(round(table.mass_number))
        if (
            species.is_aggregate
            or species.atomic_number != table.z
            or species.symbol.casefold() != table.symbol.casefold()
        ):
            msg = (
                "HZE spectrum species does not match the selected silicon LET "
                f"table Z={table.z}, A={expected_mass_number}, {table.symbol}."
            )
            raise ValueError(msg)
        if species.mass_number != expected_mass_number:
            mass_number_mismatch_reason = (
                f"{HZE_SI_LET_MASS_NUMBER_MISMATCH_REASON_PREFIX} for "
                f"Z={table.z} {table.symbol}: spectrum A={species.mass_number}, "
                f"silicon LET table A={expected_mass_number}"
            )

    extra: tuple[tuple[str, str], ...] = ()
    reasons: list[str] = []
    if is_gcr_zero_al_point_input(spectrum):
        operator = GCR_ZERO_AL_POINT_LET_MODEL
        output_centers = zero_al_point_let_centers(spectrum, table) if let_centers is None else let_centers
        output_edges = _log_edges_from_centers(output_centers)
        ledger = map_point_source_to_let(
            energy=spectrum.x, ordinates=spectrum.y, table_energy=table.energy_mev_per_nucleon,
            table_let=table.let_total_mev_cm2_mg, let_edges=output_edges,
        )
        output_counts = ledger.counts
        low = max(spectrum.x[0], table.energy_mev_per_nucleon[0])
        high = min(spectrum.x[-1], table.energy_mev_per_nucleon[-1])
        extra = (
            ("measure", "piecewise_linear_point_source_on_Si_intersection"),
            ("si_interpolation", "piecewise_linear_total_let_all_preimages"),
            ("ledger_scope", f"single_ion_Z={table.z}"),
            ("energy_overlap_MeV_per_nucleon", f"{low:.17g}..{high:.17g}" if high > low else "empty"),
            ("source_integral", repr(ledger.source_integral)),
            ("supported_integral", repr(ledger.supported_integral)),
            ("outside_si_table_integral", repr(ledger.outside_table_integral)),
            ("below_let_window_integral", repr(ledger.below_let_integral)),
            ("above_let_window_integral", repr(ledger.above_let_integral)),
            ("mapped_integral", repr(ledger.mapped_integral)),
            ("integral_unit", "cm^-2" if spectrum.quantity in _FLUENCE_QUANTITIES else "cm^-2 s^-1"),
        )
        if high <= low or low != spectrum.x[0] or high != spectrum.x[-1]:
            reasons.append(f"GCR LET energy domain incomplete: Z={table.z} Si table does not cover the full source interval")
        if ledger.below_let_integral or ledger.above_let_integral:
            reasons.append(f"GCR Si LET window excludes part of the supported Z={table.z} particle measure")
    else:
        operator = HZE_SI_LET_MODEL
        energy_edges = (spectrum.bin_edges if spectrum.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
                        else _log_edges_from_centers(spectrum.x))
        assert energy_edges is not None
        let_values = tuple(table.total_let_at_energy(energy) for energy in spectrum.x)
        output_centers = _default_let_centers(let_values) if let_centers is None else let_centers
        output_edges = _log_edges_from_centers(output_centers)
        legacy_counts = [0.0 for _ in output_centers]
        for index, let_value in enumerate(let_values):
            output_index = _locate_bin(let_value, output_edges)
            if output_index is not None:
                energy_width = energy_edges[index + 1] - energy_edges[index]
                legacy_counts[output_index] += spectrum.y[index] * energy_width
        output_counts = tuple(legacy_counts)

    output_values = tuple(
        count / (output_edges[index + 1] - output_edges[index])
        for index, count in enumerate(output_counts)
    )
    output_quantity, output_unit = _output_quantity_and_unit(spectrum.quantity)

    output = derive_spectrum(
        spectrum,
        x=output_centers,
        y=output_values,
        x_unit=Unit.LET,
        y_unit=output_unit,
        quantity=output_quantity,
        particle=Particle.HZE,
        model=model or f"{spectrum.model}+Z{table.z}_{table.symbol}+{operator}",
        axis_kind=SpectrumAxisKind.LINEAR_ENERGY_TRANSFER,
        let_role=LetSpectrumRole.HZE_SPECIES,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        bin_edges=output_edges,
        transformation=TransformationStep(
            name=operator,
            version="1",
            parameters=(
                ("target", "silicon"),
                ("z", str(table.z)),
                ("stopping_component_used", "legacy_table_total"),
                ("direct_ionization_let_convention", "not_qualified"),
                *extra,
            ),
        ),
        additional_dataset_refs=("stopping/hze_si_let.csv",),
    )
    if output.axis_kind is not None:
        output = mark_spectrum_incomplete(
            output,
            "HZE silicon LET dataset is quarantined after integrity audit",
            *reasons,
        )
    if mass_number_mismatch_reason is not None:
        output = mark_spectrum_incomplete(output, mass_number_mismatch_reason)
    return output


def _required_text(row: Mapping[str, str | None], column: str, line_number: int) -> str:
    value = row.get(column)

    if value is None or not value.strip():
        msg = f"Missing required column {column!r} at HZE Si LET CSV line {line_number}."
        raise ValueError(msg)

    return value.strip()


def load_hze_si_let_tables(path: str | Path) -> dict[int, HzeSiLetTable]:
    """Load normalized HZE silicon LET CSV tables."""

    rows_by_z: dict[int, list[tuple[float, float, float, float, str, float, float]]] = {}

    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = set(reader.fieldnames or ())
        missing_columns = _REQUIRED_COLUMNS - fieldnames

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            msg = f"HZE Si LET CSV is missing columns: {missing}."
            raise ValueError(msg)

        for line_number, row in enumerate(reader, start=2):
            z = int(_required_text(row, "z", line_number))
            rows_by_z.setdefault(z, []).append(
                (
                    float(_required_text(row, "energy_mev_per_nucleon", line_number)),
                    float(_required_text(row, "let_total_mev_cm2_mg", line_number)),
                    float(_required_text(row, "let_electronic_mev_cm2_mg", line_number)),
                    float(_required_text(row, "let_nuclear_mev_cm2_mg", line_number)),
                    _required_text(row, "symbol", line_number),
                    float(_required_text(row, "mass_number", line_number)),
                    float(_required_text(row, "mass_to_charge", line_number)),
                )
            )

    tables: dict[int, HzeSiLetTable] = {}

    for z, rows in rows_by_z.items():
        rows.sort(key=lambda row: row[0])
        first = rows[0]
        tables[z] = HzeSiLetTable(
            z=z,
            symbol=first[4],
            mass_number=first[5],
            mass_to_charge=first[6],
            energy_mev_per_nucleon=tuple(row[0] for row in rows),
            let_total_mev_cm2_mg=tuple(row[1] for row in rows),
            let_electronic_mev_cm2_mg=tuple(row[2] for row in rows),
            let_nuclear_mev_cm2_mg=tuple(row[3] for row in rows),
        )

    return tables
