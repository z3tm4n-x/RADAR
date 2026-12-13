"""Proton LET spectrum construction in silicon."""

from __future__ import annotations

import csv
from bisect import bisect_left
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
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit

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


def _default_let_centers(let_values: tuple[float, ...]) -> tuple[float, ...]:
    min_let = min(let_values)
    max_let = max(let_values)

    if min_let <= 0.0:
        msg = "LET values must be positive."
        raise ValueError(msg)

    if min_let == max_let:
        return (min_let / 2.0, min_let, min_let * 2.0)

    if len(let_values) == 1:
        return (min_let, max_let)

    log_min = log(min_let)
    log_max = log(max_let)
    n = len(let_values)

    return tuple(exp(log_min + (log_max - log_min) * index / (n - 1)) for index in range(n))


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

    if spectrum.source not in (RadiationSource.SEP, RadiationSource.GCR, RadiationSource.ERB):
        msg = "Proton LET conversion requires a SEP, GCR or ERB proton spectrum."
        raise ValueError(msg)

    if spectrum.particle is not Particle.PROTON:
        msg = "Proton LET conversion requires a proton spectrum."
        raise ValueError(msg)

    if spectrum.x_unit is not Unit.MEV:
        msg = "Proton LET conversion requires an energy grid in MeV."
        raise ValueError(msg)

    energy_edges = (
        spectrum.bin_edges
        if spectrum.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
        else _log_edges_from_centers(spectrum.x)
    )
    assert energy_edges is not None
    let_values = tuple(table.electronic_let_at_energy(energy) for energy in spectrum.x)
    if any(v <= 0 for v in let_values):
        raise ValueError("Proton ionization LET requires positive electronic stopping.")

    output_centers = let_centers
    if output_centers is None:
        output_centers = _default_let_centers(let_values)

    output_edges = _log_edges_from_centers(output_centers)
    output_counts = [0.0 for _ in output_centers]

    for index, let_value in enumerate(let_values):
        output_index = _locate_bin(let_value, output_edges)

        if output_index is None:
            continue

        energy_width = energy_edges[index + 1] - energy_edges[index]
        output_counts[output_index] += spectrum.y[index] * energy_width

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
        particle=Particle.PROTON,
        model=model or f"{spectrum.model}+{PROTON_SI_LET_MODEL}",
        axis_kind=SpectrumAxisKind.LINEAR_ENERGY_TRANSFER,
        let_role=LetSpectrumRole.PROTON_DIAGNOSTIC,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        bin_edges=output_edges,
        transformation=TransformationStep(
            name=PROTON_SI_LET_MODEL,
            version="2",
            parameters=(("target", "silicon"), ("stopping", "electronic_only")),
        ),
        additional_dataset_refs=("stopping/proton_si_let.csv",),
    )
    if output.axis_kind is not None:
        output = mark_spectrum_incomplete(
            output,
            "proton Si electronic LET histogram is diagnostic, not a direct-ionization SEE input",
        )
    return output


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
