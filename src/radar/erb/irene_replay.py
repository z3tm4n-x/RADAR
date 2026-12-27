"""Opt-in replay of the three exact Step 4.3 IRENE midpoint trajectories.

No final spectra or peak probe values are cached. The native CLI is still
required for the common UTC/local peak trajectory of the selected mission.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import CalculationConfig
from radar.erb import irene as model
from radar.erb.irene_io import IreneSamples

# Deterministic output of scripts.pack_irene_blocks46. A caller-supplied digest
# alone must not authorize a different set of measurements.
_APPROVED_SHA256 = "8a0e5f66136c564de316b709217e7f198e917db5d242486d397f249f05d2669b"
_INDEX_SHA256 = "b5a65598359aacc2244e353f2b2002bbf37d3d5b766a467c7dddf783f8df69f8"
_SPECIES = ("proton", "electron")
_Array = NDArray[np.float64]
_Record = dict[str, Any]


def _grid_digest() -> str:
    grids = {
        "proton": (model.AP9_KNOTS_MEV, model.AP9_MEV),
        "electron": (model.AE9_KNOTS_MEV, model.AE9_MEV),
    }
    return sha256(json.dumps(grids, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class IreneBlockReplay:
    """A pinned local input, independent of the installed IRENE location."""

    path: Path
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or str(self.path).startswith(("//", "\\\\")):
            raise ValueError("IRENE block replay requires a local file.")
        if not isinstance(self.sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.sha256):
            raise ValueError("Expected lowercase IRENE blocks SHA-256.")

    def open(self, config: CalculationConfig, version: str) -> _ReplayCase:
        if not config.irene_full_mission or config.methodology.profile != DEFAULT_ENGINEERING_PROFILE:
            raise ValueError("IRENE replay requires the full engineering mission.")
        if self.sha256 != _APPROVED_SHA256:
            raise ValueError("Unapproved IRENE blocks SHA-256.")
        with self.path.open("rb") as stream:
            raw = stream.read(8 * 1024 * 1024)
        if sha256(raw).hexdigest() != self.sha256:
            raise ValueError("IRENE blocks SHA-256 mismatch.")
        data = json.loads(raw)
        if (data["schema"] != "radar.irene.step43.midpoints.1"
                or data["index_sha256"] != _INDEX_SHA256):
            raise ValueError("Incompatible IRENE Step 4.3 archive.")
        for name, run in data["cases"].items():
            if (run["orbit"] == asdict(config.orbit) and run["mission"] == asdict(config.mission)
                    and run["kp"] == config.kp and run["model"] == version):
                return _ReplayCase(name, run["blocks"], run["probes"], _grid_digest())
        raise ValueError("No matching IRENE orbit, mission or model in the Step 4.3 archive.")


@dataclass(frozen=True)
class _ReplayCase:
    name: str
    blocks: list[_Record]
    probes: _Record
    grids: str

    def observe(
        self, index: int, positions: _Array, dt: _Array, times: _Array,
        proton: model._MissionIntegral, electron: model._MissionIntegral,
    ) -> None:
        # Regenerate the exact Step 4.3 block key, including every coordinate
        # and every time weight; an equal duration or row count is insufficient.
        key = dict(
            schema="radar.irene.mean.mission.cells.v1",
            version=model.IreneMissionErbModel.midpoint_version,
            orbit=self.name, scale=2, index=index, rows=len(dt),
            seconds=float(dt.sum()), grids=self.grids,
            positions=sha256(positions.tobytes()).hexdigest(),
            weights=sha256(dt.tobytes()).hexdigest(),
        )
        if index >= len(self.blocks) or self.blocks[index]["key"] != key:
            raise ValueError(f"{self.name}: IRENE trajectory or grid mismatch at block {index}.")
        block = self.blocks[index]
        for species, acc in zip(_SPECIES, (proton, electron), strict=True):
            part = block[species]
            acc.rows += len(dt)
            acc.diagnostics.update(part["diagnostics"])
            acc.flux_files.update(bytes.fromhex(part["flux_sha256"]))
            acc.adiabat_files.update(bytes.fromhex(part["adiabat_sha256"]))
            acc.fluence += part["fluence"]
            np.maximum(acc.peak, part["peak"], out=acc.peak)
            # Only the first occurrence of each global positive maximum is
            # needed. Even a block with no winners can complete a neighbour.
            pairs = np.asarray(block["peak_rows"].get(species, []), dtype=np.intp)
            channels, rows = pairs.reshape(-1, 2).T
            acc.brackets.update(times, channels, rows)

    def check_count(self, blocks: int, probes: int) -> None:
        if len(self.blocks) != blocks or any(self.probes[s]["rows"] != probes for s in _SPECIES):
            raise ValueError("IRENE replay block or peak probe count mismatch.")

    def verify_probes(self, samples: tuple[IreneSamples, IreneSamples]) -> None:
        for species, data in zip(_SPECIES, samples, strict=True):
            expected = self.probes[species]
            if (data.flux_sha256 != expected["flux_sha256"]
                    or data.adiabat_sha256 != expected["adiabat_sha256"]):
                raise ValueError(f"IRENE {species} peak probe SHA-256 mismatch.")
