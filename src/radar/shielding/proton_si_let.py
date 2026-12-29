"""Proton LET spectrum construction in silicon."""

from __future__ import annotations

import csv
from bisect import bisect_left
from dataclasses import dataclass
from math import ceil, exp, isfinite, log, log10
from pathlib import Path
from typing import Mapping

from radar.core.spectra import Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import (
    LetSpectrumRole,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.shielding.point_let import (
    PointLetMapping,
    map_binned_source_to_let,
    map_point_source_to_let,
)

PROTON_SI_LET_MODEL = "proton_si_let_histogram"

_REQUIRED_COLUMNS = {
    "energy_mev",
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
class ProtonSiLetTable:
    """Proton LET table in silicon."""

    energy_mev: tuple[float, ...]
    let_total_mev_cm2_mg: tuple[float, ...]
    let_electronic_mev_cm2_mg: tuple[float, ...]
    let_nuclear_mev_cm2_mg: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.energy_mev)

        if n < 2:
            msg = "Proton Si LET table must contain at least two points."
            raise ValueError(msg)

        for values, name in (
            (self.let_total_mev_cm2_mg, "total LET"),
            (self.let_electronic_mev_cm2_mg, "electronic LET"),
            (self.let_nuclear_mev_cm2_mg, "nuclear LET"),
        ):
            if len(values) != n:
                msg = f"Proton Si {name} array must match energy array length."
                raise ValueError(msg)

        _validate_positive_increasing(self.energy_mev, "energy")
        _validate_positive(self.let_total_mev_cm2_mg, "total LET")
        _validate_nonnegative(self.let_electronic_mev_cm2_mg, "electronic LET")
        _validate_nonnegative(self.let_nuclear_mev_cm2_mg, "nuclear LET")

    def electronic_let_at_energy(self, energy_mev: float) -> float:
        """Mass electronic stopping in Si, MeV cm²/mg (ionization only)."""
        return _interpolate_strict(
            x=energy_mev,
            xp=self.energy_mev,
            fp=self.let_electronic_mev_cm2_mg,
            quantity="proton Si electronic LET",
        )

    def total_let_at_energy(self, energy_mev: float) -> float:
        """Electronic + nuclear mass stopping for checks, not ionization LET."""

        return _interpolate_strict(
            x=energy_mev,
            xp=self.energy_mev,
            fp=self.let_total_mev_cm2_mg,
            quantity="proton Si total LET",
        )


def _validate_finite(values: tuple[float, ...], name: str) -> None:
    if any(not isfinite(value) for value in values):
        msg = f"Proton Si LET table {name} values must be finite."
        raise ValueError(msg)


def _validate_positive(values: tuple[float, ...], name: str) -> None:
    _validate_finite(values, name)

    if any(value <= 0.0 for value in values):
        msg = f"Proton Si LET table {name} values must be positive."
        raise ValueError(msg)


def _validate_nonnegative(values: tuple[float, ...], name: str) -> None:
    _validate_finite(values, name)

    if any(value < 0.0 for value in values):
        msg = f"Proton Si LET table {name} values must be non-negative."
        raise ValueError(msg)


def _validate_positive_increasing(values: tuple[float, ...], name: str) -> None:
    _validate_positive(values, name)

    if any(right <= left for left, right in zip(values, values[1:])):
        msg = f"Proton Si LET table {name} values must be strictly increasing."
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

    index = bisect_left(xp, x) - 1
    fraction = (x - xp[index]) / (xp[index + 1] - xp[index])
    return fp[index] + fraction * (fp[index + 1] - fp[index])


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


def _default_let_grid(
    let_values: tuple[float, ...],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Keep the original interior boundaries; clip the two outer cells to Si."""
    low, high = min(let_values), max(let_values)
    # Match the nominal resolution of the HZE display grid (20 steps/decade).
    steps = max(1, ceil(20 * (log10(high) - log10(low))))
    log_low = log(low)
    log_high = log(high)
    midpoint = low + (high - low) / 2
    if not low < midpoint < high:
        # A constant or one-ULP synthetic curve has no representable bin
        # centre inside its image. Retain the legacy display for this atom.
        centers = (low / 2.0, low, high * 2.0)
        return centers, _log_edges_from_centers(centers)
    step = (log_high - log_low) / steps
    interior = tuple(exp(log_low + i * step) for i in range(1, steps))
    edges = (low, *_log_edges_from_centers((low, *interior, high))[1:-1], high)
    first = low + (edges[1] - low) / 2
    last = high - (high - edges[-2]) / 2
    if not (low < first < edges[1] and edges[-2] < last < high):
        # Very narrow support can admit one finite bin but not two.
        return (midpoint,), (low, high)
    return (first, *interior, last), edges


def _output_quantity_and_unit(quantity: SpectrumQuantity) -> tuple[SpectrumQuantity, Unit]:
    if quantity in _FLUENCE_QUANTITIES:
        return SpectrumQuantity.LET_DIFFERENTIAL_FLUENCE, Unit.DIFFERENTIAL_LET_FLUENCE

    if quantity in _FLUX_QUANTITIES:
        return SpectrumQuantity.LET_DIFFERENTIAL_FLUX, Unit.DIFFERENTIAL_LET_FLUX

    msg = "Proton LET conversion requires an energy fluence or flux spectrum."
    raise ValueError(msg)


def proton_energy_spectrum_to_let_spectrum(
    *,
    spectrum: Spectrum1D,
    table: ProtonSiLetTable,
    let_centers: tuple[float, ...] | None = None,
    model: str | None = None,
) -> Spectrum1D:
    """Convert shielded proton energy spectrum to a LET spectrum in silicon."""
    output, _ = map_proton_spectrum_to_let(
        spectrum=spectrum, table=table, let_centers=let_centers, model=model,
    )
    return output


def map_proton_spectrum_to_let(
    *,
    spectrum: Spectrum1D,
    table: ProtonSiLetTable,
    let_centers: tuple[float, ...] | None = None,
    model: str | None = None,
) -> tuple[Spectrum1D, PointLetMapping]:
    """Push the represented proton spectrum through all electronic Si branches.

    The ledger separates particles outside the table from those outside a
    caller-selected LET window. No observation time or angular factor is applied.
    """

    if spectrum.source not in (RadiationSource.SEP, RadiationSource.GCR, RadiationSource.ERB):
        msg = "Proton LET conversion requires a SEP, GCR or ERB proton spectrum."
        raise ValueError(msg)

    if spectrum.particle is not Particle.PROTON:
        msg = "Proton LET conversion requires a proton spectrum."
        raise ValueError(msg)

    if spectrum.x_unit is not Unit.MEV:
        msg = "Proton LET conversion requires an energy grid in MeV."
        raise ValueError(msg)

    stopping = table.let_electronic_mev_cm2_mg
    if any(v <= 0 for v in stopping):
        raise ValueError("Proton ionization LET requires positive electronic stopping.")
    if let_centers is None:
        output_centers, output_edges = _default_let_grid(stopping)
    else:
        output_centers, output_edges = let_centers, _log_edges_from_centers(let_centers)
    if spectrum.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE:
        assert spectrum.bin_edges is not None
        domain = spectrum.bin_edges
        ledger = map_binned_source_to_let(
            energy_edges=domain, ordinates=spectrum.y, table_energy=table.energy_mev,
            table_let=stopping, let_edges=output_edges,
        )
    else:
        domain = spectrum.x
        ledger = map_point_source_to_let(
            energy=domain, ordinates=spectrum.y, table_energy=table.energy_mev,
            table_let=stopping, let_edges=output_edges,
        )
    output_values = tuple(
        count / (right - left)
        for count, left, right in zip(ledger.counts, output_edges[:-1], output_edges[1:], strict=True)
    )
    output_quantity, output_unit = _output_quantity_and_unit(spectrum.quantity)

    output = derive_spectrum(
        spectrum,
        x=output_centers,
        y=output_values,
        x_unit=Unit.LET,
        y_unit=output_unit,
        quantity=output_quantity,
        particle=Particle.PROTON,
        model=model or f"{spectrum.model}+{PROTON_SI_LET_MODEL}",
        axis_kind=SpectrumAxisKind.LINEAR_ENERGY_TRANSFER,
        let_role=LetSpectrumRole.PROTON_DIAGNOSTIC,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        bin_edges=output_edges,
        transformation=TransformationStep(
            name=PROTON_SI_LET_MODEL,
            version="4",
            parameters=(
                ("target", "silicon"),
                ("stopping", "electronic_only"),
                ("si_interpolation", "linear_linear_piecewise"),
                ("source_basis", spectrum.ordinate_basis.value),
                ("measure", "all_let_preimages"),
                ("covered_energy_integral", format(ledger.supported_integral, ".17g")),
                ("omitted_energy_integral", format(ledger.outside_table_integral, ".17g")),
                ("below_let_integral", format(ledger.below_let_integral, ".17g")),
                ("above_let_integral", format(ledger.above_let_integral, ".17g")),
            ),
        ),
        additional_dataset_refs=("stopping/proton_si_let.csv",),
    )
    reasons = ["proton Si electronic LET is diagnostic, not a direct-ionization SEE input"]
    low, high = table.energy_mev[0], table.energy_mev[-1]
    if domain[0] < low or domain[-1] > high:
        reasons.append(
            f"{spectrum.source.value.upper()} proton LET covers only the overlap "
            f"with Si table {low:g}..{high:g} MeV"
        )
    if ledger.below_let_integral or ledger.above_let_integral:
        reasons.append("Proton LET window excludes part of the Si-supported spectrum")
    return mark_spectrum_incomplete(output, *reasons), ledger


def _required_text(row: Mapping[str, str | None], column: str, line_number: int) -> str:
    value = row.get(column)

    if value is None or not value.strip():
        msg = f"Missing required column {column!r} at proton Si LET CSV line {line_number}."
        raise ValueError(msg)

    return value.strip()


def load_proton_si_let_table(path: str | Path) -> ProtonSiLetTable:
    """Load normalized proton silicon LET CSV table."""

    rows: list[tuple[float, float, float, float]] = []

    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = set(reader.fieldnames or ())
        missing_columns = _REQUIRED_COLUMNS - fieldnames

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            msg = f"Proton Si LET CSV is missing columns: {missing}."
            raise ValueError(msg)

        for line_number, row in enumerate(reader, start=2):
            rows.append(
                (
                    float(_required_text(row, "energy_mev", line_number)),
                    float(_required_text(row, "let_total_mev_cm2_mg", line_number)),
                    float(_required_text(row, "let_electronic_mev_cm2_mg", line_number)),
                    float(_required_text(row, "let_nuclear_mev_cm2_mg", line_number)),
                )
            )

    rows.sort(key=lambda row: row[0])

    return ProtonSiLetTable(
        energy_mev=tuple(row[0] for row in rows),
        let_total_mev_cm2_mg=tuple(row[1] for row in rows),
        let_electronic_mev_cm2_mg=tuple(row[2] for row in rows),
        let_nuclear_mev_cm2_mg=tuple(row[3] for row in rows),
    )
