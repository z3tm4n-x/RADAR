"""Compare v1 source-grid report keys and hashes in both editable and wheel installs."""

import hashlib
from pathlib import Path

from radar.validation import source_grid_matrix

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "radar"


def test_source_grid_pins_match_checkout() -> None:
    paths = set(PACKAGE.rglob("*.py"))
    paths.update(
        p for p in (PACKAGE / "data" / "normative").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    expected = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }
    assert "src/radar/validation/source_grid_matrix.py" in expected
    assert "src/radar/data/normative/index.json" in expected
    assert source_grid_matrix._pins() == expected


if __name__ == "__main__":
    # CI runs this script in isolated mode with only the wheel and runtime dependencies.
    assert not Path(source_grid_matrix.__file__).resolve().is_relative_to(PACKAGE)
    test_source_grid_pins_match_checkout()
