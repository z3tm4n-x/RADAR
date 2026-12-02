"""Portable controls for the finite-source Al floor report (no private matrix needed)."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_catima_al_floor

    return check_catima_al_floor


def _row(source: str = "sep", mode: str = "peak", shield: float = 1.) -> dict[str, Any]:
    missing = [] if source == "sep" else [84, 85, 86, 87, 88, 89, 91]
    count = 24 if source == "sep" else 91
    floor = shield / 10
    supported = 2. - floor
    return {"source": source, "mode": mode, "shield_g_cm2": shield,
            "integral_unit": "cm^-2 s^-1" if mode == "peak" else "cm^-2",
            "requested_ion_count": count, "supported_ion_count": count - len(missing),
            "missing_ions": missing, "status": "INCOMPLETE", "input_integral_all_requested": 2,
            "source_integral_scope": "all_requested_ions", "transport_metric_scope": "available_pairs_only",
            "values": {"source_integral": 2, "unresolved_low_residual_integral": floor,
                       "represented_integral": supported, "supported_exit_integral": supported,
                       "mapped_let_integral": supported, "missing_pair_input_integral": 0,
                       "outside_al_domain_integral": 0, "outside_si_domain_integral": 0,
                       "below_output_window_integral": 0, "above_output_window_integral": 0,
                       **{f"let_ge_{t}": .1/t for t in (1, 5, 10, 20, 40, 60, 100)}}}


def _matrix(audit: ModuleType) -> dict[str, Any]:
    cases = [_row(s, m, x) for s in ("gcr", "sep") for m in ("peak", "cumulative")
             for x in (0., .01, .1, 1., 3., 10.)]
    ions = [{**{k: r[k] for k in ("source", "mode", "shield_g_cm2")}, "z": z,
             "missing_pair": z in r["missing_ions"], "source_exactly_zero_on_declared_grid": True,
             "values": None if z in r["missing_ions"] else
             {"unresolved_low_residual_integral": r["values"]["unresolved_low_residual_integral"] if z == 2 else 0.}}
            for r in cases for z in range(2, 2+r["requested_ion_count"])]
    return {"bundle_sha256": audit.BUNDLE_SHA, "gcr_lag_boundary_grid": True,
            "preflight": {"levels": [1, 2, 4], "finite_point_source_domains": {}},
            "schema_version": "radar.stage4.source-grid-matrix.v1", "time_multiplier": "none",
            "normative_export_allowed": False,
            "scenarios": [{"scenario": orbit, "levels": [{"level": 4, "hze_aggregates": list(cases),
                                                           "hze_cases": ions}]}
                          for orbit in ("LEO", "GEO", "HEO")]}


def test_complete_finite_inventory_and_bounds(audit: ModuleType) -> None:
    data = audit.summarize(_matrix(audit))
    assert len(data["rows"]) == 72 and data["normative_export_allowed"] is False
    assert set(data["max_unresolved_fraction_rows"]) == {"gcr", "sep"}
    for r in data["max_unresolved_fraction_rows"].values():
        assert r["unresolved_fraction_of_input"] == .5 and r["al_g_cm2"] == 10
        assert r["unresolved"] == r["input"] - r["represented_energy"]
        assert r["mapped_si_let"] == r["supported_exit_ge_floor"] == 1
        assert r["supported_let_ge_threshold"]["100"] == .001
        assert r["largest_floor_contributor"] == {"z": 2, "integral": 1., "fraction_of_unresolved": 1.}
    assert all(r["largest_floor_contributor"] is None for r in data["rows"] if r["al_g_cm2"] == 0)


def test_unresolved_by_species_must_agree(audit: ModuleType) -> None:
    m = _matrix(audit)
    m["scenarios"][0]["levels"][0]["hze_cases"][0]["values"]["unresolved_low_residual_integral"] = .1
    with pytest.raises(ValueError, match="Particle balance"):
        audit.summarize(m)


@pytest.mark.parametrize("name,value", [
    ("outside_al_domain_integral", 1.), ("missing_pair_input_integral", .001),
    ("below_output_window_integral", .01), ("outside_si_domain_integral", .2),
    ("supported_exit_integral", 1.), ("mapped_let_integral", 0.),
    ("let_ge_100", 2.), ("unresolved_low_residual_integral", float("nan")),
])
def test_reject_unsupported_floor_only_claim(
    audit: ModuleType, name: str, value: float,
) -> None:
    r = _row()
    r["values"][name] = value
    with pytest.raises(ValueError):
        audit.summarize_row("LEO", r)


def test_missing_or_duplicate_case_wrong_units_and_bad_pin(audit: ModuleType, tmp_path: Path) -> None:
    m = _matrix(audit)
    m["scenarios"][0]["levels"][0]["hze_aggregates"].pop()
    with pytest.raises(ValueError, match="Missing or duplicate"):
        audit.summarize(m)
    m = _matrix(audit)
    cases = m["scenarios"][0]["levels"][0]["hze_aggregates"]
    cases.append(cases[0])
    with pytest.raises(ValueError, match="Missing or duplicate"):
        audit.summarize(m)
    r = _row()
    r["integral_unit"] = "cm^-2"
    with pytest.raises(ValueError, match="units"):
        audit.summarize_row("HEO", r)
    p = tmp_path / "not-the-source.gz"
    p.write_bytes(b"not gzip")
    with pytest.raises(ValueError, match="SHA-256"):
        audit.run(p)
