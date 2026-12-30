"""Assemble a private Windows x64 copy from a trusted wheel and local model files."""

import argparse
from hashlib import file_digest
from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys
import sysconfig
from zipfile import ZipFile

from radar.erb.irene_cli import _FILES, verify_installation
from radar.shielding.hze_policy import DEFAULT_CATIMA_SHA256
from radar.version import __version__

HERE = Path(__file__).resolve().parent
IGNORE = shutil.ignore_patterns(
    "__pycache__", "*.pyc", "*.pyo", "tests", "test", "*.pyi", "*.pxd", "*.pyx"
)


def copy(source: Path, target: Path, relative: str) -> None:
    origin, dest = source / relative, target / relative
    if origin.is_dir():
        shutil.copytree(origin, dest, ignore=IGNORE)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, dest)


def interpreter(runtime: Path) -> None:
    base = Path(sys.base_prefix)
    for name in ("python.exe", "python3.dll", "python313.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        copy(base, runtime, name)
    for f in (base / "DLLs").iterdir():
        if f.suffix in (".dll", ".pyd") and not f.name.startswith(
            ("_test", "_ctypes_test", "_tkinter", "tcl", "tk", "xx")
        ):
            copy(base, runtime, "DLLs/" + f.name)
    shutil.copytree(
        base / "Lib", runtime / "Lib",
        ignore=shutil.ignore_patterns(
            "site-packages", "__pycache__", "*.pyc", "test", "tests", "idlelib", "venv",
            "ensurepip", "tkinter", "turtledemo", "turtle.py", "lib2to3",
        ),
    )
    for name in ("launcher.py", "python313._pth"):
        copy(HERE, runtime, name)


def dependencies(site: Path) -> None:
    for package, files in {
        "numpy": ("numpy", "numpy.libs"),
        "scipy": ("scipy", "scipy.libs"),
        "python-dateutil": ("dateutil",),
        "six": ("six.py",),
        "spacepy": tuple("spacepy/" + name for name in (
            "__init__.py", "coordinates.py", "datamodel.py", "igrf.py", "lib.py",
            "time.py", "libspacepy.dll.a", "irbempy/__init__.py", "irbempy/libirbem.dll.a",
            "ctrans", "toolbox", "libs", "data/tai-utc.dat", "data/igrf14coeffs.txt",
            "data/TS07D",
        )),
    }.items():
        dist = distribution(package)
        location = Path(dist.locate_file(""))
        for name in files:
            copy(location, site, name)
        for f in dist.files or ():
            if f.parts[0].endswith(".dist-info") and (
                f.name in ("METADATA", "WHEEL") or "licenses" in f.parts
                or f.name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "COPYRIGHT"))
            ):
                copy(location, site, str(f))


def irene(source: Path, dest: Path) -> None:
    root = verify_installation(source.resolve())
    for name in _FILES:
        folder = "win64/bin" if name.endswith((".dll", ".exe")) else "modelData"
        copy(root, dest, f"{folder}/{name}")
    for dll in (root / "win64/bin").glob("*.dll"):
        if not dll.name.startswith(("Qt", "impi", "libfabric")) and "mpi" not in dll.name:
            copy(root, dest, "win64/bin/" + dll.name)
    copy(root, dest, "version_1.58.001.txt")
    copy(root, dest, "documents/Licenses")
    verify_installation(dest.resolve())


def build() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wheel", "catima", "irene", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gl4", type=Path, help="Prepared rows for this exact native DLL")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13) or sysconfig.get_platform() != "win-amd64":
        parser.error("Build with CPython 3.13 for Windows x64.")
    if args.wheel.name != f"radar_radiation-{__version__}-cp313-cp313-win_amd64.whl":
        parser.error("Expected the matching RADAR Windows wheel.")
    with args.catima.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != DEFAULT_CATIMA_SHA256:
            parser.error("Unexpected CATIMA SHA-256.")
    out = args.output.resolve()
    out.mkdir()
    runtime = out / "runtime"
    interpreter(runtime)
    site = runtime / "Lib/site-packages"
    dependencies(site)
    with ZipFile(args.wheel) as wheel:
        wheel.extractall(site)
    irene(args.irene, runtime / "Irene")
    data = runtime / "share/radar"
    data.mkdir(parents=True)
    shutil.copyfile(args.catima, data / "catima_hze.json")
    if args.gl4:
        for response in args.gl4.glob("gl4-rows-v1-*.bin"):
            copy(args.gl4, data / "gl4", response.name)
    for name in ("RADAR.cmd", "README.txt"):
        text = (HERE / name).read_text(encoding="utf-8")
        (out / name).write_text(text, encoding="utf-8", newline="\r\n")
    print(out)


if __name__ == "__main__":
    build()
