"""Check package selection in pytest, then verify the installed wheel under python -I."""

import ctypes
import importlib
from importlib.metadata import distribution
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib

import radar

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "radar"


def _runtime_paths() -> set[str]:
    modules = {
        p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")
        if "validation" not in p.relative_to(PACKAGE).parts
    }
    modules.remove("shielding/stopping_tables.py")
    data = {
        p.relative_to(PACKAGE).as_posix() for p in (PACKAGE / "data").rglob("*")
        if p.is_file() and p.suffix in {".csv", ".dat", ".json", ".asc", ".txt"}
    }
    return modules | data


def test_explicit_wheel_modules_cover_all_runtime_transport() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    modules = config["tool"]["setuptools"]["py-modules"]
    assert not any("srim" in path.lower() or path.startswith("validation/") for path in _runtime_paths())
    expected = {
        path for path in _runtime_paths()
        if path.startswith(("validation/", "shielding/")) and not path.endswith("/__init__.py")
    }
    assert {m.removeprefix("radar.").replace(".", "/") + ".py" for m in modules} == expected


def _verify_installed_wheel() -> None:
    """Run directly under python -I without importing the checkout or installing dev extras."""
    from radar.__main__ import main
    from radar.data.integrity import (
        load_normative_integrity_manifest, validate_normative_resource_integrity,
    )
    from radar.data.pstar_silicon import load_pstar_silicon
    from radar.dose.electron_shieldose2 import load_elbrbas2_database
    from radar.erb.resources import load_ae8_ap8_radbelt_maps
    from radar.shielding.resources import load_normative_shielding_tables

    installed = Path(radar.__file__).resolve().parent
    assert installed != PACKAGE
    files = distribution("radar-radiation").files
    assert files and all(
        p.parts[0] == "radar" or p.parts[0].endswith(".dist-info") for p in files
    )
    actual = {
        p.relative_to(installed).as_posix() for p in installed.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert not any("srim" in path.lower() or path.startswith("validation/") for path in actual)
    source_files = _runtime_paths()
    native = "shielding/_gl4_native" + (".dll" if os.name == "nt" else ".so")
    expected = source_files | {native}
    assert actual == expected, (sorted(expected - actual), sorted(actual - expected))
    # Compiled by the build backend, never copied from the user's environment.
    assert callable(ctypes.CDLL(str(installed / native)).responses)
    for path in sorted(source_files):
        assert (installed / path).read_bytes() == (PACKAGE / path).read_bytes(), path
        if path.endswith(".py") and not path.endswith("__init__.py"):
            importlib.import_module("radar." + path[:-3].replace("/", "."))
    for entry in load_normative_integrity_manifest().resources:
        validate_normative_resource_integrity(entry.path)
    assert len(load_pstar_silicon().energy_mev) == 133
    assert len(load_ae8_ap8_radbelt_maps()) == 4
    load_normative_shielding_tables(include_hze=False)
    load_elbrbas2_database(installed / "data/shieldose2/elbrbas2.dat")
    with TemporaryDirectory() as work:
        for choice in ("AE9/AP9", "AE8/AP8"):
            path = str(Path(work) / (choice.replace("/", "-") + ".json"))
            assert main(["init", path, "--erb-model", choice, "--perigee-km", "400",
                         "--apogee-km", "400", "--inclination-deg", "51.6",
                         "--launch-year", "2026", "--lifetime-years", "5",
                         "--assessment-mode", "cumulative"]) == 0
            assert main(["show", path]) == 0
    print(f"Installed RADAR: {len(expected)} matching files, both ERB project types readable.")


if __name__ == "__main__":
    _verify_installed_wheel()
