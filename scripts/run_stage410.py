"""Reproducible, sequential and restartable offline stage 4.10 queue."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

from radar.__main__ import _build_argument_parser, _calculation_config_from_init_args, main as radar
from radar.project_io import read_project_file
from radar.report_io import write_new_json_report
from radar.validation.stage4_spectra import _runtime_input_hashes
from scripts.stage410_checks import audit, fast_vs_dense, observe, refine_maps, require
from scripts.stage410_plan import BASE, CASES, MODES, PROFILES, REFERENCES, plan


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    """Atomic replacement of this run's own progress file, never of a result."""
    tmp = path.with_suffix(f".{os.getpid()}.{os.urandom(4).hex()}.tmp")
    write_new_json_report(tmp, data)
    tmp.replace(path)


def pins():
    from radar.erb.irbem import irbem_binary_sha256
    from radar.shielding.mission_local import LIB

    files = {}
    for profile in PROFILES.values():
        files.update(_runtime_input_hashes(profile))
    scripts = Path(__file__).parent
    for name in (
        "run_stage410",
        "stage410_plan",
        "stage410_checks",
        "check_irene_grid",
        "check_erb_sampling",
        "check_mission_project",
        "check_stage45_identity",
        "check_irene_mean_al",
        "stage45_erb_inputs",
    ):
        files[name] = digest(scripts / f"{name}.py")
    files["gl4_native"] = digest(LIB)
    files["irbem_native"] = irbem_binary_sha256()
    return files


def register(root):
    from radar.erb.irene_cli import _FILES, verify_installation
    from radar.shielding.hze_policy import load_default_catima

    check_inputs()
    verify_installation()
    load_default_catima()
    inputs = dict(pins=pins(), irene=_FILES)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root.mkdir(exist_ok=False, parents=True)
    write_new_json_report(
        root / "manifest.json",
        dict(
            registered=utc(),
            commit=commit,
            **inputs,
            **plan(),
        ),
    )
    print(
        "Registered",
        len(BASE),
        "base,",
        len(CASES) - len(BASE),
        "extra,",
        len(REFERENCES),
        "dense IRENE and",
        len(REFERENCES),
        "map comparisons",
        flush=True,
    )


def check_inputs():
    parser = _build_argument_parser()
    for case in CASES.values():
        args = parser.parse_args(["init", "input.json", *case.init_args()])
        require(_calculation_config_from_init_args(args) == case.expected(), case.key)


def project(case, folder, cache, workers):
    src, dst = folder / "input.json", folder / "result.json"
    require(radar(["init", str(src), *case.init_args()]) == 0, "init failed")
    require(read_project_file(src).calculation_config == case.expected(), "Wrong input")
    started = monotonic()
    with observe() as (inputs, tracks):
        require(
            radar(
                [
                    "run",
                    str(src),
                    "--output",
                    str(dst),
                    "--workers",
                    str(workers),
                    "--cache-dir",
                    str(cache),
                ]
            )
            == 0,
            "run failed",
        )
    elapsed = monotonic() - started
    buf = io.StringIO()
    with redirect_stdout(buf):
        require(radar(["show", str(dst), "--spectral-coverage"]) == 0, "show failed")
    output = buf.getvalue()
    require(
        sum(line.startswith("Al ") for line in output.splitlines()) == 11 * len(case.depths)
        and "Нормативный выпуск: не разрешён" in output,
        "Unexpected CLI coverage",
    )
    return dict(
        case=case.key,
        run_seconds=elapsed,
        sha256=digest(dst),
        input_sha256=digest(src),
        **audit(case, dst, inputs, tracks),
    )


def pilot(root, workers):
    check_inputs()
    root.mkdir(exist_ok=False, parents=True)
    write_new_json_report(root / "design.json", plan())
    for key in ("GEO_8_peak", "GEO_9_cumulative"):
        folder = root / key
        folder.mkdir()
        write_new_json_report(
            folder / "audit.json", project(CASES[key], folder, root / "cache", workers)
        )
        print(key, "checked", flush=True)


@contextmanager
def locked(root):
    """A kernel-held lock is released after a crash. Keep it across worker launches."""
    with (root / "queue.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def receipt(root, key, fingerprint):
    """Skip a completed task only after validating its manifest, report and files."""
    record = load(root / "done" / f"{key}.json")
    require(record["manifest"] == fingerprint and record["key"] == key, "Different matrix")
    folder = root / key / str(int(record["attempt"]))
    path = folder / "audit.json"
    require(digest(path) == record["audit"], f"{key}: changed report")
    report = load(path)
    if key in CASES:
        require(
            report["case"] == key
            and digest(folder / "result.json") == report["sha256"]
            and digest(folder / "input.json") == report["input_sha256"],
            f"{key}: changed project",
        )
    else:
        require(report["orbit"] == key.split("_")[0], "Wrong comparison orbit")
    return report


def worker(root, key, attempt, workers):
    folder = root / key / str(attempt)
    cache = root / "cache"
    if key in CASES:
        result = project(CASES[key], folder, cache, workers)
    else:
        name, kind = key.split("_")
        require(name in REFERENCES and kind in ("dense", "maps"), "Unknown reference")
        model, check = ("8", refine_maps) if kind == "maps" else ("9", fast_vs_dense)
        fingerprint = digest(root / "manifest.json")
        reports = {m: receipt(root, f"{name}_{model}_{m}", fingerprint) for m in MODES}
        result = check(name, reports, cache, workers)
    write_new_json_report(folder / "audit.json", result)


def run_one(root, key, workers, fingerprint):
    n = 1
    while (root / key / str(n)).exists():
        n += 1
    folder = root / key / str(n)
    folder.mkdir(parents=True)
    with (folder / "run.log").open("xb") as log:
        code = subprocess.call(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-u",
                "-m",
                "scripts.run_stage410",
                "worker",
                str(root),
                "--key",
                key,
                "--attempt",
                str(n),
                "--workers",
                str(workers),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    if code:
        print(utc(), key, "FAILED", code, folder / "run.log", flush=True)
        return None
    require(
        digest(root / "manifest.json") == fingerprint
        and pins() == load(root / "manifest.json")["pins"],
        "Code or data drift during task. Result not accepted.",
    )
    write_new_json_report(
        root / "done" / f"{key}.json",
        dict(
            key=key,
            manifest=fingerprint,
            attempt=n,
            audit=digest(folder / "audit.json"),
            finished=utc(),
        ),
    )
    return receipt(root, key, fingerprint)


def queue(root, workers, limit=None):
    with locked(root):
        manifest = root / "manifest.json"
        fingerprint = digest(manifest)
        frozen = load(manifest)
        expected = json.loads(json.dumps(plan()))
        require(all(frozen[k] == value for k, value in expected.items()), "Plan changed")
        require(frozen["pins"] == pins(), "Source or dataset mismatch")
        completed, failed, outside, review = [], [], [], []
        statuses = {}
        started = consecutive = 0

        def update(state, key=None):
            publish(
                root / "status.json",
                dict(
                    state=state,
                    current=key,
                    utc=utc(),
                    pid=os.getpid(),
                    workers=workers,
                    manifest=fingerprint,
                    total=len(frozen["order"]),
                    completed=len(completed),
                    base_projects=sum(c.key in completed for c in BASE),
                    checks=statuses,
                    extra_projects=sum(
                        k in completed and bool(c.control) for k, c in CASES.items()
                    ),
                    dense_comparisons=sum(k.endswith("_dense") for k in completed),
                    map_comparisons=sum(k.endswith("_maps") for k in completed),
                    failed=failed,
                    outside_fast_target=outside,
                    normative_export_allowed=False,
                    map_convergence_review=review,
                ),
            )
            print(
                utc(), state, key or "", len(completed), "done", len(failed), "failed", flush=True
            )

        try:
            for key in frozen["order"]:
                if (root / "done" / f"{key}.json").exists():
                    report = receipt(root, key, fingerprint)
                else:
                    if (root / "PAUSE").exists() or (limit and started >= limit):
                        update("paused", key)
                        return
                    if shutil.disk_usage(root).free < 12 * 1024**3:
                        update("paused_low_space", key)
                        return
                    require(
                        digest(manifest) == fingerprint and frozen["pins"] == pins(),
                        "Source or dataset changed; restart on the pinned version",
                    )
                    update("running", key)
                    started += 1
                    report = run_one(root, key, workers, fingerprint)
                    if report is None:
                        failed.append(key)
                        consecutive += 1
                        update("paused_errors" if consecutive >= 3 else "task_failed", key)
                        if consecutive >= 3:
                            return
                        continue
                completed.append(key)
                consecutive = 0
                for label, count in report.get("status_counts", {}).items():
                    statuses[label] = statuses.get(label, 0) + count
                if "within_fast_target" in report and not all(
                    report["within_fast_target"].values()
                ):
                    outside.append(key)
                if (
                    key.endswith("_maps")
                    and report["all_products"]["below_one_percent"] is not True
                ):
                    review.append(key)
            update("finished_with_errors" if failed else "finished")
        except BaseException:
            update("interrupted")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "register", "run", "worker"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--limit", type=int, help="Pause after this many new jobs")
    parser.add_argument("--key", choices=plan()["order"], help=argparse.SUPPRESS)
    parser.add_argument("--attempt", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "register":
        register(args.root)
    elif args.action == "pilot":
        pilot(args.root, args.workers)
    elif args.action == "run":
        queue(args.root, args.workers, args.limit)
    elif args.key and args.attempt:
        worker(args.root, args.key, args.attempt, args.workers)
    else:
        parser.error("Missing worker inputs")


if __name__ == "__main__":
    main()
