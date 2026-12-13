"""Shared file contract for offline IRENE and the independent integral replay."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Literal

import numpy as np

IRENE_VERSION = "1.58.001"
_UNDEFINED = -1.0e31  # IRENE User's Guide, Appendix E, p. 83 (AdiabatOut).


@dataclass(frozen=True)
class IreneScenario:
    """One reproducible realisation. None at the call site means the static Mean map."""

    mode: Literal["Perturbed", "MonteCarlo"]
    number: int
    epoch_mjd: float | None = None

    def __post_init__(self) -> None:
        # User's Guide 1.58.001, pp. 15, 17, 22. Never restart MC on each chunk.
        if self.mode not in ("Perturbed", "MonteCarlo"):
            raise ValueError("Unsupported IRENE scenario mode.")
        if type(self.number) is not int or not 1 <= self.number <= 999:
            raise ValueError("IRENE scenario number must be an integer in 1..999.")
        if self.mode == "MonteCarlo":
            if (
                self.epoch_mjd is None
                or type(self.epoch_mjd) not in (int, float)
                or not math.isfinite(self.epoch_mjd)
            ):
                raise ValueError("MonteCarlo requires a common finite MJD epoch.")
        elif self.epoch_mjd is not None:
            raise ValueError("MCEpoch applies only to MonteCarlo.")

    @property
    def flux_suffix(self) -> str:
        prefix = "pert" if self.mode == "Perturbed" else "mc"
        return f"{prefix}_flux_{self.number:03d}"


@dataclass(frozen=True)
class IreneSamples:
    """Validated omnidirectional rows and independent 90-degree diagnostics."""

    flux: np.ndarray
    lm90: np.ndarray
    missing_pair90: np.ndarray
    flux_sha256: str
    adiabat_sha256: str

    @property
    def positive_lm90(self) -> np.ndarray:
        # Only for diagnostics and replay of the historical three-model mask.
        return (self.lm90 > 0) & (self.lm90 < 1.0e30)

    def diagnostics(self) -> dict[str, int]:
        positive = np.any(self.flux > 0, axis=1)
        fill = self.lm90 == _UNDEFINED
        return {
            "lm_positive_90": int(self.positive_lm90.sum()),
            "lm_fill_90": int(fill.sum()),
            "lm_other_90": int(np.count_nonzero(~fill & ~self.positive_lm90)),
            "nonzero_lm_fill_90": int(np.count_nonzero(positive & fill)),
            "missing_pair_90": int(self.missing_pair90.sum()),
            "nonzero_missing_pair_90": int(np.count_nonzero(positive & self.missing_pair90)),
            "zero_vectors": int(np.count_nonzero(~positive)),
        }


def _read_table(
    path: Path,
    header_count: int,
    labels: dict[int, str],
    suffix: str,
    positions: np.ndarray,
    width: int,
) -> tuple[np.ndarray, str, list[str]]:
    """Accept only the rounded, ordered IRENE 1.58.001 GEO-km export."""
    raw = path.read_bytes()
    lines = raw.decode("ascii").splitlines()
    if (
        len(lines) < header_count
        or not all(s.startswith("#") for s in lines[:header_count])
        or not lines[0].startswith("# Irene Model output file:")
        or lines[0].partition(":")[2].strip().replace("\\", "/").split("/")[-1] != path.name
        or not lines[header_count - 1].rstrip().endswith(suffix)
    ):
        raise ValueError(f"{path.name}: wrong columns or units")
    for index, value in labels.items():
        if lines[index].partition(":")[2].strip() != value:
            raise ValueError(f"{path.name}: wrong header at line {index + 1}")
    data = np.loadtxt(lines[header_count:], delimiter=",", ndmin=2)
    if data.shape != (len(positions), 4 + width) or not np.isfinite(data).all():
        raise ValueError(f"{path.name}: incomplete or non-finite table")
    if (
        np.max(np.abs(data[:, 0] - positions[:, 0])) * 86400 > 0.00044
        or np.max(np.abs(data[:, 1:4] - positions[:, 1:4])) > 5.1e-7
    ):
        raise ValueError(f"{path.name}: time or geographic position mismatch")
    return data[:, 4:], hashlib.sha256(raw).hexdigest(), lines[:header_count]


def read_irene_samples(
    folder: Path,
    name: str,
    positions: np.ndarray,
    energies: tuple[float, ...],
    *,
    differential: bool = False,
    scenario: IreneScenario | None = None,
) -> IreneSamples:
    """Validate all flux rows independently of the diagnostic coordinates."""
    version = IRENE_VERSION
    if name not in ("AP9", "AE9"):
        raise ValueError("Unsupported IRENE particle model.")
    kind = "1PtDiff" if differential else "Integral"
    units = "(#/cm^2/s/MeV)" if differential else "(#/cm^2/s)"
    system = "GEO (Geographic) Cartesian in km"
    suffix = "mean_flux" if scenario is None else scenario.flux_suffix
    path = folder / f"{name}_out_{suffix}.txt"
    if (
        positions.ndim != 2
        or positions.shape[1] != 4
        or not len(positions)
        or not np.isfinite(positions).all()
        or (np.diff(positions[:, 0]) <= 0).any()
    ):
        raise ValueError("Expected finite, ordered MJD/GEO rows")
    flux, sha, header = _read_table(
        path,
        14,
        {
            1: version,
            3: name,
            4: {"AP9": "H+", "AE9": "e-"}[name],
            5: kind,
            6: "Omnidirectional",
            9: "Modified Julian Date",
            10: system,
            11: "comma",
        },
        units,
        positions,
        len(energies),
    )
    energy_line = header[7]
    if (
        not energy_line.startswith("# Energy levels (MeV):")
        or tuple(map(float, energy_line.partition(":")[2].split())) != energies
    ):
        raise ValueError(f"{name}: mismatched energy thresholds")
    if (
        (flux < 0).any()
        or (flux >= 1e30).any()
        or (not differential and (np.diff(flux, axis=1) > 0).any())
    ):
        raise ValueError(f"{name}: invalid {kind} spectrum")
    aux, aux_sha, _ = _read_table(
        folder / f"{name}_out_adiabat.txt",
        12,
        {1: version, 7: "Modified Julian Date", 8: system, 9: "comma"},
        "pitchAngle(deg),BLocal(nT),BEquat(nT),MLT(hr),BlocX(nT),BlocY(nT),BlocZ(nT),Lm,K,Phi,L*,Hmin(km),AlphaEq(deg)",
        positions,
        13,
    )
    if not np.all(aux[:, 0] == 90):
        raise ValueError(f"{name}: expected 90 degree trace diagnostics")
    # K, Phi and Hmin are columns 8, 9 and 11 after MJD and GEO xyz.
    # AdiabatOut reports only one pitch angle, not a model validity flag.
    missing = (aux[:, 8] == _UNDEFINED) | ((aux[:, 9] == _UNDEFINED) & (aux[:, 11] == _UNDEFINED))
    return IreneSamples(flux, aux[:, 7], missing, sha, aux_sha)


def read_irene(
    folder: Path,
    name: str,
    positions: np.ndarray,
    energies: tuple[float, ...],
    *,
    differential: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, str | int]]:
    """Preserve the historical positive-Lm comparison, not a flux validity test."""
    data = read_irene_samples(folder, name, positions, energies, differential=differential)
    flux, valid = data.flux, data.positive_lm90
    return (
        flux,
        valid,
        {
            "flux_sha256": data.flux_sha256,
            "adiabat_sha256": data.adiabat_sha256,
            "nonzero_without_lm": int(np.count_nonzero(np.any(flux[~valid] != 0, axis=1))),
        },
    )
