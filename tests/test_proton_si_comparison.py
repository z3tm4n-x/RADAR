"""Knot-only legacy comparison; PSTAR checks below use original printed output."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from radar.validation.proton_si_comparison import compare_packaged_tables


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return compare_packaged_tables()


def test_common_node_counts_domain_and_no_interpolation(report: dict[str, Any]) -> None:
    assert (report["legacy_node_count"], report["pstar_node_count"]) == (105, 133)
    assert report["common_node_count"] == 69
    assert report["common_domain_mev"] == [0.1, 1000.0]
    energies = [row["energy_mev"] for row in report["rows"]]
    assert len(set(energies)) == len(energies) == 69
    assert energies == sorted(energies)
    assert not {0.11, 0.125, 10_000.0}.intersection(energies)
    assert report["normative_export_allowed"] is False


def test_component_extrema_and_aggregate_not_implied(report: dict[str, Any]) -> None:
    for column, low, high in [
        ("electronic", -1.7244318970, 1.2646577953), ("total", -1.9045558004, 1.1321157791),
    ]:
        summary = report[column]
        assert summary["signed_min"]["energy_mev"] == 0.1
        assert summary["signed_min"]["legacy_minus_pstar_percent_of_pstar"] == pytest.approx(low)
        assert summary["signed_max"]["energy_mev"] == 0.225
        assert summary["signed_max"]["legacy_minus_pstar_percent_of_pstar"] == pytest.approx(high)
        assert summary["largest_absolute_difference"] == summary["signed_min"]
        assert summary["equal_after_rounding_both_to_4_significant_figures"] == 0
    assert report["nuclear"]["status"] == "not_comparable_missing_legacy_nuclear_column"
    assert report["nuclear"]["relative_difference_percent"] is None
    for row in report["rows"]:
        assert row["pstar_nuclear"] > 0.0 == row["legacy_nuclear_placeholder"]
        assert row["legacy_total"] == row["legacy_electronic"]
        assert row["pstar_total"] == pytest.approx(
            row["pstar_electronic"] + row["pstar_nuclear"], rel=1e-14, abs=0)


@pytest.mark.parametrize(("energy", "printed"), [
    (0.1, ("5.044E+02", "9.262E-01", "5.053E+02")),
    (0.225, ("3.694E+02", "4.842E-01", "3.699E+02")),
    (1.0, ("1.753E+02", "1.385E-01", "1.754E+02")),
    (100.0, ("5.836E+00", "2.108E-03", "5.838E+00")),
    (1000.0, ("1.801E+00", "2.383E-04", "1.801E+00")),
])
def test_independent_pstar_program_checkpoints(
    report: dict[str, Any], energy: float, printed: tuple[str, str, str]
) -> None:
    # Original STAR 1.2 PCONV -> PSTAR (14 SILICON; ENG.PRO; gfortran 15, -O0).
    # Original output sha256 ad2921ff6516dcd44c980115643b1a765119e25132bdae9cc0887605efdb3a26.
    # Its FORMAT(1P6E11.3) writes 4 significant figures in MeV cm²/g. Compare
    # with a half-digit interval, NOT a fixed relative tolerance or exact floats.
    row, = [r for r in report["rows"] if r["energy_mev"] == energy]
    for component, token in zip(("electronic", "nuclear", "total"), printed, strict=True):
        rounded = Decimal(token)
        exponent = rounded.as_tuple().exponent
        assert isinstance(exponent, int)
        half_last_place = Decimal(1).scaleb(exponent) / 2
        candidate = Decimal(str(row[f"pstar_{component}"])) * 1000
        assert abs(candidate - rounded) <= half_last_place


def test_offline_module_stdout_is_replayable_json(report: dict[str, Any]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    process = subprocess.run(
        [sys.executable, "-m", "radar.validation.proton_si_comparison"],
        capture_output=True, check=True, text=True, timeout=30, env=env,
    )
    assert json.loads(process.stdout) == report
