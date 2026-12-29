"""RADAR project metadata."""

from typing import Final

from radar.version import __version__

PROJECT_SCHEMA_VERSION: Final[str] = "1.2"
PROJECT_PROGRAM_NAME: Final[str] = "RADAR"
# Bump when numerical semantics change, even within a package release.
CALCULATION_ALGORITHM_ID: Final[str] = "radar.spectra.100gev.union.gcr-cutoff.v6"


def algorithm_for_version(version: str) -> str:
    """Keep the original algorithm and checksum when reading an earlier run."""
    if version == __version__:
        return CALCULATION_ALGORITHM_ID
    if version == "0.2.4":
        return "radar.spectra.100gev.union.exit-junction.v5"
    if version == "0.2.3":
        return "radar.spectra.100gev.union.let-edges.v4"
    if version == "0.2.2":
        return "radar.spectra.100gev.union.exit-10kev.v3"
    if version == "0.2.1":
        return "radar.spectra.100gev.union.proton-let.v2"
    if version == "0.2.0":
        return "radar.spectra.100gev.union.ap9-boundary.v1"
    raise ValueError(f"Неизвестная версия алгоритма расчёта RADAR {version}.")
