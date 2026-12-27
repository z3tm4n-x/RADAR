"""Read the selected K fluence columns from a local OST 1044 change 2 PDF (pypdf)."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

PDF = "232c84bf7fb6c2d3aec11c44827bcf01a6b6964366a8d0059ff36cd5b143a9e1"
# PDF leaves, number of cells including energy, column index, row count.
COLUMNS: dict[str, dict[str, tuple[tuple[int, ...], int, int, int]]] = {
    "electron": {
        "GEO": ((151,), 19, 18, 24),
        "LEO": ((152,), 17, 1, 24),
        "HEO": ((154,), 7, 1, 24),
    },
    "proton": {
        "GEO": ((159, 160), 19, 18, 38),
        "LEO": ((161, 162), 17, 1, 38),
        "HEO": ((164,), 7, 1, 38),
    },
    "sep": {
        "GEO": ((169, 170), 18, 17, 41),
        "LEO51": ((169, 170), 18, 1, 41),
        "LEO98": ((171, 172), 18, 1, 41),
        "HEO": ((174,), 7, 1, 41),
        "HEO45": ((174,), 7, 2, 41),
        "HEO90": ((174,), 7, 3, 41),
    },
}


def extract(path: Path, *, all_sep: bool = False) -> dict[str, Any]:
    from pypdf import PdfReader  # type: ignore[import-not-found]

    if sha256(path.read_bytes()).hexdigest() != PDF:
        raise ValueError("This page and column mapping requires the verified 269-leaf edition.")
    doc = PdfReader(path)
    columns = COLUMNS
    if all_sep:
        # A source upper bound does not require guessing an orbit from K.3.3.
        columns = {
            f"K.3.{i}": {str(c): (group, width, c, 41) for c in range(1, width)}
            for i, (group, width) in enumerate(
                [((169, 170), 18), ((171, 172), 18), ((173,), 7), ((174,), 7)], 1
            )
        }
    pages = {
        i: doc.pages[i - 1].extract_text()
        for i in {
            i for cases in columns.values() for group, _, _, _ in cases.values() for i in group
        }
    }
    out: dict[str, Any] = {}
    for species, mapping in columns.items():
        out[species] = {}
        for key, (group, width, column, n) in mapping.items():
            lines = [
                line.split()
                for i in group
                for line in pages[i].splitlines()
                if re.match(r"^\s*\d,\d\dE", line)
            ]
            if len(lines) != n or any(len(lin) != width for lin in lines):
                raise ValueError(f"{group}: check row or column alignment")
            # K.1.2 has a fourth significant digit at 1700 km (1,000E+15).
            if not all(re.fullmatch(r"\d,\d{2,3}E[+-]\d{1,2}", v) for lin in lines for v in lin):
                raise ValueError(f"{group}: damaged scientific notation")
            x = [float(lin[0].replace(",", ".")) for lin in lines]
            y = [float(lin[column].replace(",", ".")) for lin in lines]
            if any(a >= b for a, b in zip(x, x[1:])):
                raise ValueError(f"{group}: unordered energies")
            out[species][key] = dict(x=x, y=y, pdf_leaves=group, column=column)
    return dict(pdf_sha256=PDF, unit="cm^-2 MeV^-1", years=10, spectra=out)


def screen(path: Path, report: Path) -> dict[str, Any]:
    """Test every K.3.1-4 column against the same external fluence upper bounds."""
    data = report.read_bytes()
    diagnostics = json.loads(data)
    raw = json.dumps(extract(path), sort_keys=True, allow_nan=False).encode()
    if sha256(raw).hexdigest() != diagnostics["reference"]:
        raise ValueError("Reference and model runs do not match")
    solar = diagnostics["solar"]
    tables = extract(path, all_sep=True)["spectra"]
    counts: dict[str, Any] = {}
    for key, columns in tables.items():
        counts[key] = {}
        for column, spectrum in columns.items():
            if spectrum["x"] != solar["x"]:
                raise ValueError("Mismatched screening energies")
            counts[key][column] = {
                q: [
                    e
                    for e, v, b in zip(solar["x"], spectrum["y"], upper, strict=True)
                    if v > 1.01 * b
                ]
                for q, upper in solar["upper"].items()
            }
    return dict(
        pdf_sha256=PDF,
        report_sha256=sha256(data).hexdigest(),
        status="diagnostic_only",
        abovemax_mev=counts,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--check-source",
        type=Path,
        help="Compare all SEP columns to the completed model diagnostics",
    )
    args = cli.parse_args()
    result = screen(args.pdf, args.check_source) if args.check_source else extract(args.pdf)
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(sha256(payload).hexdigest())
