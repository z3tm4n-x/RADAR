"""Report storage must not alter values, provenance or existing evidence."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from radar.validation.report_io import write_new_json_report


@pytest.mark.parametrize("suffix", [".json", ".json.gz", ".JSON.GZ"])
def test_round_trip_exact_values_and_utf8(tmp_path: Path, suffix: str) -> None:
    report = {"условия": "ОСТ", "values": [0., 1e-250, 1.2345678901234567],
              "normative_export_allowed": False, "missing": None}
    path = tmp_path / "nested" / f"report{suffix}"
    write_new_json_report(path, report)
    payload = path.read_bytes()
    if suffix.lower().endswith(".gz"):
        payload = gzip.decompress(payload)
    assert json.loads(payload) == report
    assert payload.endswith(b"\n")
    assert "условия".encode() in payload


def test_compressed_repeats_are_identical_with_no_filename_or_time(tmp_path: Path) -> None:
    first, second, plain = (tmp_path / name for name in ("first.gz", "second.gz", "plain.json"))
    report = {"b": [3., 1e-200], "a": False}
    for path in (first, second, plain):
        write_new_json_report(path, report)
    assert first.read_bytes() == second.read_bytes()
    assert gzip.decompress(first.read_bytes()) == plain.read_bytes()
    header = first.read_bytes()[:10]
    assert header[:4] == b"\x1f\x8b\x08\x00"  # no optional filename field
    assert header[4:8] == b"\x00\x00\x00\x00"  # no generation timestamp
    assert header[9] == 255  # no host operating-system identity


@pytest.mark.parametrize("suffix", [".json", ".gz"])
def test_existing_artifact_is_not_overwritten(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"existing{suffix}"
    path.write_bytes(b"keep original")
    with pytest.raises(FileExistsError):
        write_new_json_report(path, {"replacement": True})
    assert path.read_bytes() == b"keep original"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), object()])
def test_invalid_report_does_not_create_output_or_parent(tmp_path: Path, bad: Any) -> None:
    path = tmp_path / "not_created" / "invalid.gz"
    with pytest.raises((ValueError, TypeError)):
        write_new_json_report(path, {"bad": bad})
    assert not path.parent.exists()
