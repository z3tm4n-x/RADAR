"""Launch the archived 4.6 CLI matrix or repeat it with the current local API."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from radar.erb.irene_cli import _database_path, verify_installation
from radar.erb.irene_replay import _APPROVED_SHA256
from radar.report_io import write_new_json_report
from radar.validation.source_grid_matrix import _pins
from scripts.check_local_mission import CASES, local_for, recalculate
from scripts.check_mission_project import GL4

ORBITS = {
    "HEO": "elliptic --perigee-km 500 --apogee-km 39700 --inclination-deg 63.4",
    "LEO": "circular --altitude-km 400 --inclination-deg 51.6",
    "GEO": "geo",
}


def cli(*args: str) -> str:
    p = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "radar", *args],
        capture_output=True,
        encoding="utf-8",
    )
    if p.returncode:
        raise RuntimeError(f"{args[0:2]}: {p.stderr[-1400:]} {p.stdout[-400:]}")
    return p.stdout


def run(folder: Path, inputs: Path, case: tuple[str, str, str]) -> dict[str, object]:
    orbit, model, mode = case
    start = time.monotonic()
    key = "_".join(case)
    src, dst = folder / f"{key}.json", folder / f"{key}_out.json"
    irene = model == "9"
    print(key, "start", flush=True)
    cli(
        "init",
        str(src),
        "--launch-year",
        "2026",
        "--lifetime-years",
        "5",
        "--assessment-mode",
        mode,
        "--kp",
        "3",
        "--sep-exceedance-probability",
        "0.1",
        "--erb-model",
        f"AE{model}/AP{model}",
        *(["--irene-full-mission"] if irene else []),
        "--orbit",
        *ORBITS[orbit].split(),
        *[x for d in ("0.01", "0.1", "1", "3", "10") for x in ("--shield-thickness", d)],
    )
    replay = (
        [
            "--irene-blocks",
            str(inputs / "s46_irene_blocks_v3.json"),
            "--irene-blocks-sha256",
            _APPROVED_SHA256,
        ]
        if irene
        else []
    )
    cli(
        "run",
        str(src),
        "--output",
        str(dst),
        "--mission-gl4",
        str(inputs / "s46_mission_gl4.json.gz"),
        "--mission-gl4-sha256",
        GL4,
        *replay,
    )
    report = cli("show", str(dst), "--spectral-coverage")
    if (
        sum(line.startswith("Al ") for line in report.splitlines()) != 55
        or "Нормативный выпуск: не разрешён" not in report
    ):
        raise ValueError(f"{key}: incomplete CLI coverage or unexpected release.")
    elapsed = round(time.monotonic() - start, 2)
    print(key, elapsed, "s", flush=True)
    return dict(case=key, seconds=elapsed, project=dst.name)


def local_matrix(inputs: Path, folder: Path, workers: int) -> None:
    """Run the current API with local GL4, not the historical 4.6 response file."""
    # Fail before the expensive GL4 build if the installed CLI cannot use
    # its modelData path from Python's temporary directory.
    with TemporaryDirectory(prefix="radar_irene_") as work:
        _database_path(verify_installation(), Path(work))
    pins = _pins()
    recalculate(inputs, folder, workers)
    if _pins() != pins:
        raise ValueError("Source or data drift during the local mission run.")
    gl4 = local_for(folder / f"{CASES[0]}.json").fingerprint
    results = [dict(case=k, project=f"{k}_out.json", local_gl4=gl4) for k in CASES]
    write_new_json_report(folder / "inputs.json", pins)
    write_new_json_report(folder / "runs.json", results)
    print("Local GL4", gl4, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folder", type=Path, default=Path("outputs/validation"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--local", action="store_true", help="use the current local GL4 API")
    args = parser.parse_args()
    if args.local:
        local_matrix(args.folder, args.output, args.workers)
        raise SystemExit(0)
    args.output.mkdir(parents=True, exist_ok=False)
    pins = _pins()
    write_new_json_report(args.output / "inputs.json", pins)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(
                lambda c: run(args.output, args.folder, c),
                product(ORBITS, ("9", "8"), ("peak", "cumulative")),
            )
        )
    if _pins() != pins:
        raise ValueError("Source or data drift during CLI run.")
    write_new_json_report(args.output / "runs.json", results)
