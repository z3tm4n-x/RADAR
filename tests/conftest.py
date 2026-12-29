"""Keep external-evidence checks explicit without weakening integrity failures.

Public checkout excludes research downloads, native runtimes and local outputs.
Only tests that actually read those artifacts (directly or through a fixture)
receive ``external_data``. Missing artifacts skip with their paths; present
artifacts still run the original hash/content checks and can fail. Synthetic
tests in the same modules remain enabled. Nothing is downloaded or regenerated.
Use ``pytest -m 'not external_data'`` for the explicitly portable subset, or
restore the pinned local evidence and use ``pytest --require-external-data``
to fail on missing inputs to any selected external-data test.
"""
from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
from math import inf, nextafter
from pathlib import Path
import subprocess
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Historical comparisons are opt-in: python -m pytest tests/archive
collect_ignore = ["archive"]


@pytest.fixture(scope="module")
def synthetic_default_catima() -> Iterator[None]:
    """Exercise all source ions without requiring the offline data installation."""
    from radar.shielding import hze_policy, resources
    from radar.shielding.catima_dataset import CatimaHzeDataset, current_projectiles
    from radar.shielding.catima_hze import CatimaIonStoppingTable, CatimaStoppingRow

    tables = {}
    for ion in current_projectiles():
        z, mass = ion["z"], ion["mass_parameter_u"]
        rows = tuple(
            CatimaStoppingRow(z, mass, material, e, 100., 1., 0.)
            for material in (13, 14) for e in (.01, 1., 100., 50000., 100000.)
        )
        guard = CatimaStoppingRow(z, mass, 13, nextafter(50000., inf), 100., 1., 0.)
        tables[z] = CatimaIonStoppingTable.from_rows(
            rows, right_limit_al=guard, dataset_ref="synthetic-wiring-only",
        )
    options = hze_policy.CatimaHzeTransportOptions(
        CatimaHzeDataset("a" * 64, tables, {"status": "INCOMPLETE"}),
    )

    def forbidden() -> None:
        raise AssertionError("CATIMA calculation read a retired HZE table")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hze_policy, "load_default_catima", lambda: options)
        patch.setattr(resources, "load_normative_hze_al_range_tables", forbidden)
        patch.setattr(resources, "load_normative_hze_si_let_tables", forbidden)
        yield


STAR = "research/nist_star_20261031/"
CATIMA = "research/ion_stopping_20261031/"
ARCHIVE = STAR + "STAR.tar.gz"
HEADER = CATIMA + "runtime/include/catima/data_ionisation_potential.h"
MANIFEST = "outputs/stopping_mass_manifest_20261031.json"
SRIM_REVISION = "d1580944d85b9aa08ce8b34bb4f80969470bd74f"
IAEA = "research/iaea_stopping_20261031/"
IAEA_ARCHIVES = (IAEA + "data.zip", IAEA + "references.zip")
RADEF = IAEA + "javanainen_esa_2009.pdf"
NYMMIK = "research/heasoft_nymmik_20261031/"
NYMMIK_LIBRARY = NYMMIK + "archive_selected/heasoft-6.37.1/attitude/lib/atFunctions/src/"
NYMMIK_SOURCES = (
    NYMMIK + "cornymmik", NYMMIK + "cornymmik.html",
    NYMMIK + "prefilter_derive.c", NYMMIK + "prefilter_prefilter.html",
    NYMMIK_LIBRARY + "atInvVect.c", NYMMIK_LIBRARY + "atVectToPol.c",
)
ASTAR_EVIDENCE = tuple(STAR + name for name in (
    "download.html", "programs.html", "readme.html", "composition_al.html",
    "composition_si.html", "live_astar_013.html", "live_astar_014.html",
))
CATIMA_RUNTIME = tuple(CATIMA + name for name in (
    "pycatima-1.982-cp312-cp312-win_amd64.whl", "pycatima-1.982.tar.gz",
    "catima-v1.91.zip", "source/catima-1.91/src/calculations.cpp",
    "source/catima-1.91/src/catima.cpp", "source/catima-1.91/include/catima/config.h",
    "runtime",
))

FIXTURE_ARTIFACTS: dict[str, dict[str, tuple[str, ...]]] = {
    "test_iaea_stopping_reference.py": {"actual_report": IAEA_ARCHIVES},
    "test_nymmik_source_validation.py": {"source_text": NYMMIK_SOURCES, "report": NYMMIK_SOURCES},
    "test_nist_astar.py": {"members": (ARCHIVE,)},
    "test_nist_astar_live.py": {"aluminum_html": (STAR + "live_astar_013.html",)},
    "test_astar_helium_controls.py": {"control_context": (ARCHIVE, HEADER)},
    "test_astar_helium_comparison.py": {
        "controls": (ARCHIVE, HEADER), "comparison_context": ASTAR_EVIDENCE,
    },
    "test_ion_stopping_comparison.py": {"candidate": tuple(CATIMA + name for name in (
        "gsi_fe56_al_100.html", "gsi_fe56_si_1000.html", "gsi_he4_si_100.html"))},
    "test_srim_source_catalog.py": {"catalog": (MANIFEST,), "copied": (MANIFEST,)},
    "test_srim_source_extension.py": {
        "baseline": (MANIFEST,), "catalog": (MANIFEST,), "copied": (MANIFEST,),
    },
    "test_srim_source_campaign.py": {"catalog": (MANIFEST,)},
    "test_srim_extension_campaign.py": {"catalog": (MANIFEST,)},
    "test_srim_source_summary.py": {"controls": (MANIFEST,)},
    "test_srim_upper_full_comparison.py": {"roster": (MANIFEST,)},
}

TEST_ARTIFACTS: dict[str, dict[str, tuple[str, ...]]] = {
    "test_iaea_stopping_comparison.py": {
        "test_retained_landing_page_matches_pinned_identity": (IAEA + "index.html",),
        "test_retained_catima_header_is_in_comparison_sources": (HEADER,),
    },
    "test_nymmik_source_validation.py": {
        "test_reader_rejects_mutated_pinned_source_without_execution": (NYMMIK + "cornymmik",),
        "test_implementation_change_during_run_invalidates_report": NYMMIK_SOURCES,
        "test_source_change_after_validation_invalidates_report": NYMMIK_SOURCES,
    },
    "test_nist_astar.py": {name: (ARCHIVE,) for name in (
        "test_pinned_archive_complete_native_grid_and_nonrelease_flags",
        "test_invalid_lookup", "test_artifact_is_immutable",
        "test_public_loader_refuses_unpinned_bytes", "test_changed_archive_during_load_is_rejected",
    )},
    "test_astar_helium_controls.py": {
        "test_wheel_header_values_are_read_without_setting_i": (HEADER,),
        "test_bad_archive_rejected_before_native_load": (HEADER,),
    },
    "test_astar_helium_comparison.py": {
        "test_exact_decimal_rounding_tie_is_not_an_online_discrepancy": (
            ARCHIVE, STAR + "live_astar_013.html"),
    },
    "test_catima_candidate_generator.py": {
        "test_retained_source_and_runtime_hashes": CATIMA_RUNTIME,
    },
    "test_iaea_stopping_controls.py": {
        "test_native_elemental_i_header_is_unchanged": (HEADER,),
        "test_generator_records_full_selection_and_all_qualification_boundaries": (HEADER,),
        "test_changed_pins_or_reference_inventory_rejected": (HEADER,),
        "test_radef_document_identity_is_verified": (RADEF,),
        "test_bad_archives_fail_before_native_loading": (HEADER, RADEF),
        "test_real_pinned_inventory_request_mapping": (*IAEA_ARCHIVES, RADEF),
    },
}


def _srim_source_bytes(relative: str, archived: str, reviewed: dict[str, str]) -> bytes:
    """Keep both revisions pinned. Never import or execute the archived Python files."""
    data = (ROOT / relative).read_bytes()
    digest = sha256(data).hexdigest()
    if digest == archived:
        return data
    if digest != reviewed.get(relative):
        raise ValueError(f"Unreviewed current SRIM source dependency: {relative}")
    result = subprocess.run(
        ["git", "--no-lazy-fetch", "cat-file", "blob", f"{SRIM_REVISION}:{relative}"],
        cwd=ROOT, capture_output=True, timeout=30,
    )
    if result.returncode or sha256(result.stdout).hexdigest() != archived:
        raise ValueError(f"Missing or invalid local SRIM source: {SRIM_REVISION}:{relative}")
    return result.stdout


@pytest.fixture(scope="session")
def srim_archive_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Replay the retained manifest against its files and the live OST ion inventory."""
    from radar.validation import srim_source_catalog as base, srim_source_extension as extension
    from scripts.build_catima_runtime_bundle import REVIEWED_SOURCE_SHA256

    directory = tmp_path_factory.mktemp("srim")
    pins = {**base.SOURCE_HASHES, extension.SOURCE_CATALOG_PATH: extension.SOURCE_CATALOG_SHA256,
            base.MANIFEST_PATH: base.MANIFEST_SHA256}
    for relative, expected in pins.items():
        payload = _srim_source_bytes(relative, expected, REVIEWED_SOURCE_SHA256)
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return directory


def required_artifacts(module: str, function: str, fixtures: set[str],
                       params: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Return explicit external dependencies only, not broad module-level skips."""
    result = set(TEST_ARTIFACTS.get(module, {}).get(function, ()))
    if "srim_archive_root" in fixtures:
        result.add(MANIFEST)
    for fixture, paths in FIXTURE_ARTIFACTS.get(module, {}).items():
        if fixture in fixtures:
            result.update(paths)
    values = params or {}
    if (module == "test_nist_astar_live.py"
            and function == "test_retained_official_responses_preserve_whole_particle_axis_and_tokens"):
        result.add(STAR + f"live_astar_{values['material']:03d}.html")
    if (module == "test_astar_helium_comparison.py"
            and function == "test_live_and_archive_are_separate_and_missing_22_5_is_explicit"):
        result.update((ARCHIVE, STAR + f"live_astar_{values['material_id']:03d}.html"))
    return tuple(sorted(result))


def _item_artifacts(item: pytest.Item) -> tuple[str, ...]:
    callspec = getattr(item, "callspec", None)
    return required_artifacts(
        item.path.name, getattr(item, "originalname", None) or item.name.split("[", 1)[0],
        set(getattr(item, "fixturenames", ())), {} if callspec is None else callspec.params,
    )


def missing_artifacts(paths: tuple[str, ...], root: Path = ROOT) -> tuple[str, ...]:
    # Do not replace integrity validation with a hash-based skip: corrupted,
    # altered or partially installed *present* artifacts must still fail tests.
    return tuple(path for path in paths if not (root / path).exists())


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-external-data", action="store_true",
        help="Treat missing retained scientific evidence for selected tests as an error.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "external_data: requires retained local scientific evidence")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if _item_artifacts(item):
            item.add_marker(pytest.mark.external_data)


def pytest_runtest_setup(item: pytest.Item) -> None:
    missing = missing_artifacts(_item_artifacts(item))
    if missing:
        reason = "External scientific evidence not included in checkout: " + ", ".join(missing)
        if item.config.getoption("--require-external-data"):
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
