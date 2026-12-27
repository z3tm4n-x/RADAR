"""What the local GL4 regression may and may not ignore."""

import json
from typing import Any

import pytest

from scripts.check_local_mission import canonical_coverage, canonical_table, checked_pins


def _entry(values: list[str]) -> dict[str, Any]:
    return dict(
        table_id="p", rows=[dict(x=1.0, value=0.0)], columns=["MeV", "cm^-2 MeV^-1"],
        metadata=[dict(key="incomplete_reasons", value=json.dumps(values))],
    )


def test_order_only_is_immaterial_to_coverage() -> None:
    a = ["a; b", "c"]
    b = ["c", "a; b"]
    old: dict[str, list[str]] = {}
    new: dict[str, list[str]] = {}
    original = canonical_table(_entry(a), old)
    assert original == canonical_table(_entry(b), new)
    for changed in (["a; b"], ["a; b", "c", "c"], ["a", "b", "c"], ["a; b", "C"]):
        assert original != canonical_table(_entry(changed), {})
    x = dict(rows=[dict(table_id="p", reason="a; b; c", status="incomplete")])
    y = dict(rows=[dict(table_id="p", reason="c; a; b", status="incomplete")])
    assert canonical_coverage(x, old) == canonical_coverage(y, new)
    with pytest.raises(ValueError, match="coverage"):
        canonical_coverage(x, new)


def test_matrix_rejects_mismatched_pin_and_duplicate_detail() -> None:
    pin = dict(key="mission_gl4_sha256", value="local")
    result = dict(log=dict(entries=[dict(details=[pin])]))
    assert checked_pins(result, "local") == {}
    with pytest.raises(ValueError, match="GL4"):
        checked_pins(result, "other")
    with pytest.raises(ValueError, match="GL4"):
        checked_pins(dict(log=dict(entries=[dict(details=[pin, pin])])), "local")
