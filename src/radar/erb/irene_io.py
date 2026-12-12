"""Shared file contract for offline IRENE and the independent integral replay."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

IRENE_VERSION = "1.58.001"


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


def read_irene(
    folder: Path,
    name: str,
    positions: np.ndarray,
    energies: tuple[float, ...],
    *,
    differential: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, str | int]]:
    """Never infer zero flux from an invalid IRENE Lm (e.g. -1e31)."""
    version = IRENE_VERSION
    if name not in ("AP9", "AE9"):
        raise ValueError("Unsupported IRENE particle model.")
    kind = "1PtDiff" if differential else "Integral"
    units = "(#/cm^2/s/MeV)" if differential else "(#/cm^2/s)"
    system = "GEO (Geographic) Cartesian in km"
    path = folder / f"{name}_out_mean_flux.txt"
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
    lm = aux[:, 7]
    valid = (lm > 0) & (lm < 1.0e30)
    return (
        flux,
        valid,
        {
            "flux_sha256": sha,
            "adiabat_sha256": aux_sha,
            "nonzero_without_lm": int(np.count_nonzero(np.any(flux[~valid] != 0, axis=1))),
        },
    )
