"""Verify the OST input hashes and checkout-relative keys of a v1 source-grid report."""

import hashlib
from pathlib import Path

from radar.validation import source_grid_matrix

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "radar"


def test_source_grid_pins_match_checkout() -> None:
    # The v1 matrix hashes the OST calculation scope, not the distribution.
    # Keep this list independent of the implementation's profile lookup.
    ost_inputs = {
        "index.json", "integrity_manifest.json",
        "ost_134_1044_2007/manifest.json", "ost_134_1044_2007/table_g_1_wolf_numbers.csv",
        "erb/igrf14coeffs.txt", "erb/ost_appendix_a_tables.json",
        "sep_hze/ost_134_1044_2007_b9.csv", "sep_protons/ost_134_1044_2007_coefficients.csv",
        "stopping/electron_al_range.csv", "stopping/proton_al_range.csv",
        "stopping/proton_si_let.csv", "tendl/p_al27_mf3_xs.csv",
        "tendl/p_al27_mf6_proton_pdf.csv", "tendl/p_al27_mf6_proton_yield.csv",
    }
    paths = set(PACKAGE.rglob("*.py"))
    paths.update(PACKAGE / "data" / "normative" / path for path in ost_inputs)
    expected = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }
    assert "src/radar/validation/source_grid_matrix.py" in expected
    assert "src/radar/data/normative/index.json" in expected
    assert source_grid_matrix._pins() == expected
