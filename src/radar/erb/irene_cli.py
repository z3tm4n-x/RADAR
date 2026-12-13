"""Local Windows IRENE 1.58.001 command-line adapter. No download or fallback."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from radar.erb.irene_io import IreneSamples, IreneScenario, read_irene_samples

IRENE_HOME_VARIABLE = "RADAR_IRENE_HOME"
# Baseline of the x64 distribution used for the paired integral comparisons.
_FILES = {
    "CmdLineIrene.exe": "c267e5676a941915ed49153fe3753e6d27f29b2a4336b1c453ae9e5204ee9f87",
    "EphemTask.exe": "df43a9aa6b554778a432349196282e4a1103b6449257928095b8893fa65a3385",
    "ConcatTask.exe": "a794475552b2da78b616396ca692c476a3ebed6657eadf11fa32fc4fcc0f5bfe",
    "FluxTask.exe": "315ca62124ae86d1543308ed8db50c5021f218e0544cdf7cc13810279973d8d8",
    "ConvertTask.exe": "1eb6e05fc965fbb52615977d07eaf6676cd32eda4273865317f092d370f4a9bc",
    "libae9ap9model_c.dll": "58784e8cbaa51a43c2b2f46590e8c20036337be4094c63e190bf42e292355ca1",
    "libadiabatmodel_c.dll": "890e54909358f6d9d883f9083203e236882f7417573d11c7f4621ad9d5708ff1",
    "libapplication_c.dll": "ba7c9a369bb881ffb57dc9df45e26eb3e2bddb74566f4ec30aba776223d03b67",
    "libcmagfield_c.dll": "01d5262a9f372deed1ba64be28a15926e31434531a1a3e86c0cc80363941e86d",
    "libephemmodel_c.dll": "7a80a78f9b9d2272b57c4c7b6b9ff51e17d22a0593625817340127f985e31ff5",
    "AE9V15_runtime_tables.mat": "ec0ce3a87be165c0000159e144f47ea2dbe189c7712b1a44d2e9112e3de9069a",
    "AP9V15_runtime_tables.mat": "ce89f4cf8180ff5f57f24eb19d20113f202cb21b8cb20fff2690d84060021709",
    "igrfDB.h5": "d1af87955b11c4516b96d0b3b474b347dd3feb98c4afef9b62edfeea64d4f992",
    "fastPhi_net.mat": "19486ef94282f3b5bc24d3434fc53b32d7a0bcad17d01454d1e8b4e929b7e773",
    "fast_hmin_net.mat": "6da578700d1bd036ad5fa42e55da4bc07ab9b8ae6e0c343797fa3a72c3bc6dc5",
}
_EXE = "CmdLineIrene.exe"


class IreneError(RuntimeError):
    """No usable engineering result. Do not select another model implicitly."""


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_installation(home: Path | None = None) -> Path:
    """Only an explicitly configured local installation can be run."""
    configured = home if home is not None else os.environ.get(IRENE_HOME_VARIABLE)
    if not configured:
        raise IreneError(f"Set {IRENE_HOME_VARIABLE} to the local IRENE 1.58.001 directory.")
    root = Path(configured)
    if not root.is_absolute() or root.as_posix().startswith("//"):
        raise IreneError(f"{IRENE_HOME_VARIABLE} must be an absolute local path.")
    root = root.resolve()
    if root.as_posix().startswith("//"):
        raise IreneError("Remote IRENE paths are not supported.")
    for name, expected in _FILES.items():
        path = root / ("win64/bin" if name.endswith((".exe", ".dll")) else "modelData") / name
        try:
            if _digest(path) != expected:
                raise IreneError(f"Unexpected IRENE 1.58.001 SHA-256: {name}")
        except OSError as exc:
            raise IreneError(f"Missing or unreadable local IRENE file: {name}") from exc
    return root


def _database_path(root: Path, work: Path) -> str:
    # The legacy CLI accepts ASCII file names. Relative paths also support a
    # non-ASCII user directory shared by the installation and the temp tree.
    db = root / "modelData"
    try:
        relative = Path(os.path.relpath(db, work)).as_posix()
    except ValueError:  # different Windows drives
        relative = db.as_posix()
    for path in (relative, db.as_posix()):
        if path.isascii() and all(c.isprintable() for c in path) and "#" not in path:
            return path
    raise IreneError("IRENE requires an ASCII path to its local modelData directory.")


def _produce(
    root: Path,
    work: Path,
    positions: np.ndarray,
    name: str,
    energies: tuple[float, ...],
    *,
    scenario: IreneScenario | None,
    last: int | None = None,
) -> None:
    db = _database_path(root, work)
    cfg = work / f"{name}.txt"
    count = 1 if scenario is None or last is None else last - scenario.number + 1
    flux_out = "Mean"
    if scenario is not None:
        flux_out = f"{scenario.mode}, {scenario.number}"
        if last is not None and last != scenario.number:
            flux_out += f"-{last}"
        if scenario.epoch_mjd is not None:
            if scenario.epoch_mjd > positions[0, 0]:
                raise ValueError("MCEpoch cannot follow the first requested instant.")
            flux_out += f"\nMCEpoch: {scenario.epoch_mjd:.12f}"
    cfg.write_text(
        f"""ModelType: {name}
FluxType: 1PtDiff
Energies: {",".join(map(str, energies))}
OutFile: {name}_out.txt
ModelDB: {db}/{name}V15_runtime_tables.mat
MagfieldDB: {db}/igrfDB.h5
KPhiNNetDB: {db}/fastPhi_net.mat
KHMinNNetDB: {db}/fast_hmin_net.mat
FluxOut: {flux_out}
AdiabatOut: true
TimeSpec: MJD
CoordSys: GEO
CoordUnits: km
DataDelim: comma
InTimeSpec: MJD
InCoordSys: GEO
InCoordUnits: km
InDataDelim: comma
OrbitFile: points.csv
""",
        encoding="ascii",
    )
    exe = root / "win64/bin" / _EXE
    try:
        job = subprocess.run(
            [str(exe), "-i", cfg.name],
            cwd=work,
            # A fixed five minutes can truncate a dense HEO run. Allow
            # additional time per requested spectrum value, not per mission year.
            timeout=300 + len(positions) * len(energies) * count / 2000,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise IreneError(f"{name}: local IRENE failed to start or timed out.") from exc
    log = job.stdout.decode("ascii", errors="replace")
    if (
        job.returncode
        or "Completed processing" not in log
        or "Progress = 100" not in log
        or re.search("error|fail|warning", log, re.I)
    ):
        raise IreneError(f"{name}: IRENE did not finish cleanly ({job.returncode}): {log[-500:]}")


def _read_one(
    work: Path,
    positions: np.ndarray,
    name: str,
    energies: tuple[float, ...],
    scenario: IreneScenario | None,
) -> IreneSamples:
    try:
        return read_irene_samples(
            work, name, positions, energies, differential=True, scenario=scenario
        )
    except (OSError, ValueError) as exc:
        raise IreneError(f"{name}: invalid IRENE output: {exc}") from exc


def _run_one(
    root: Path,
    work: Path,
    positions: np.ndarray,
    name: str,
    energies: tuple[float, ...],
    *,
    scenario: IreneScenario | None = None,
) -> IreneSamples:
    _produce(root, work, positions, name, energies, scenario=scenario)
    return _read_one(work, positions, name, energies, scenario)


def _validate_request(
    positions: np.ndarray,
    proton: tuple[float, ...],
    electron: tuple[float, ...],
    *,
    home: Path | None = None,
) -> Path:
    root = verify_installation(home)
    if os.name != "nt":
        raise IreneError("Local IRENE support requires the Windows x64 distribution.")
    if (
        positions.ndim != 2
        or positions.shape[1] != 4
        or not len(positions)
        or not np.isfinite(positions).all()
        or np.any(np.diff(positions[:, 0]) <= 0)
    ):
        raise ValueError("Invalid MJD/GEO trajectory.")
    for energies, lo, hi in ((proton, 0.1, 2000.0), (electron, 0.04, 10.0)):
        if (
            len(energies) < 2
            or not all(type(v) in (float, int) and lo <= v <= hi for v in energies)
            or np.any(np.diff(energies) <= 0)
        ):
            raise ValueError("Invalid IRENE energy grid.")
    return root


def worker_count(workers: int | None = None) -> int:
    """Bound native process count; a single worker retains serial execution."""
    if workers is None:
        cpu_count = getattr(os, "process_cpu_count", os.cpu_count)()
        return min(4, cpu_count or 1)
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("IRENE workers must be an integer in 1..4.")
    return workers


def _ranges(first: int, last: int, parts: int) -> Iterator[tuple[int, int]]:
    """Contiguous scenario IDs, never a split along the trajectory."""
    count = last - first + 1
    parts = min(parts, count)
    for i in range(parts):
        yield first + count * i // parts, first + count * (i + 1) // parts - 1


def _produce_group(
    root: Path,
    work: Path,
    positions: np.ndarray,
    proton: tuple[float, ...],
    electron: tuple[float, ...],
    start: IreneScenario | None,
    last: int,
    workers: int,
) -> dict[tuple[str, int], Path]:
    """Run isolated native jobs. Reading starts only after all jobs succeeded."""
    first = start.number if start else 0
    # In Monte Carlo the electronic maps dominate. In Perturbed the costs
    # are closer. A job always gets the original MCEpoch and every time row.
    p_jobs = 1 if start is None or start.mode == "MonteCarlo" else max(1, workers // 2)
    e_jobs = max(1, workers - p_jobs)
    tasks = []
    paths = {}
    trajectory = work / "points.csv"
    np.savetxt(trajectory, positions, delimiter=",", fmt="%.12f")
    for name, grid, parts in (("AP9", proton, p_jobs), ("AE9", electron, e_jobs)):
        for lo, hi in _ranges(first, last, parts):
            folder = work
            if workers > 1:
                folder = work / f"{name}_{lo:03d}"
                folder.mkdir()
                shutil.copyfile(trajectory, folder / trajectory.name)
            scenario = replace(start, number=lo) if start else None
            tasks.append(
                partial(
                    _produce,
                    root,
                    folder,
                    positions,
                    name,
                    grid,
                    scenario=scenario,
                    last=hi if scenario else None,
                )
            )
            for n in range(lo, hi + 1):
                paths[name, n] = folder
    if workers == 1:
        for task in tasks:
            task()
    else:
        # The context waits on sibling processes even on failure. Temporary
        # files must not be removed while a native writer is still running.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(task) for task in tasks]
            for job in jobs:
                job.result()
    return paths


def run_irene(
    positions: np.ndarray,
    proton: tuple[float, ...],
    electron: tuple[float, ...],
    *,
    home: Path | None = None,
    scenario: IreneScenario | None = None,
    workers: int | None = None,
) -> tuple[IreneSamples, IreneSamples]:
    """Run both species in an isolated directory; return both or neither."""
    root = _validate_request(positions, proton, electron, home=home)
    with TemporaryDirectory(prefix="radar_irene_") as folder:
        work = Path(folder)
        n = scenario.number if scenario else 0
        paths = _produce_group(
            root, work, positions, proton, electron, scenario, n, worker_count(workers)
        )
        p = _read_one(paths["AP9", n], positions, "AP9", proton, scenario)
        e = _read_one(paths["AE9", n], positions, "AE9", electron, scenario)
        return p, e


def run_irene_batch(
    positions: np.ndarray,
    proton: tuple[float, ...],
    electron: tuple[float, ...],
    *,
    start: IreneScenario,
    last: int,
    home: Path | None = None,
    workers: int | None = None,
) -> Iterator[tuple[int, IreneSamples, IreneSamples]]:
    """Request native scenario ranges, never a static Percentile map.

    Limit scratch disk to 40 members per species and read only one pair
    at a time. Missing or invalid members invalidate the whole calculation.
    """
    if type(last) is not int or not start.number <= last <= 999:
        raise ValueError("Invalid IRENE scenario range.")
    limit = worker_count(workers)
    root = _validate_request(positions, proton, electron, home=home)
    for lo in range(start.number, last + 1, 40):
        hi = min(last, lo + 39)
        first = replace(start, number=lo)
        with TemporaryDirectory(prefix="radar_irene_") as folder:
            work = Path(folder)
            paths = _produce_group(root, work, positions, proton, electron, first, hi, limit)
            for number in range(lo, hi + 1):
                scenario = replace(first, number=number)
                yield (
                    number,
                    _read_one(paths["AP9", number], positions, "AP9", proton, scenario),
                    _read_one(paths["AE9", number], positions, "AE9", electron, scenario),
                )
