"""Extract spectral columns of ОСТ 134-1044-2007, change 2, appendices К and Л.

Requires pypdf and the pinned local PDF. Pages are printed numbers; column 0 is
the first ordinate (not the abscissa). No interpolation, time conversion, or
guessing the orbit of a representative spectrum. Keep ambiguous rows separately.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Iterator

PDF = "232c84bf7fb6c2d3aec11c44827bcf01a6b6964366a8d0059ff36cd5b143a9e1"
# Cross-checked with pdfplumber's spatial text order, including all 1,972
# printed rows before filtering. The PDF hash alone cannot detect parser drift.
ROWS = "3eb47d83d59a80e146655b1af0032d1cd326171d6bcfa439f02c987d27fb3113"
DEPTHS = (0.01, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0)
ELLIPSES = {3: ((20000, 320), (250000, 520)), 4: ((40000, 600), (40000, 1500))}
REGIONS = (
    "круговые H ≤ 3000 км, i ≤ 52°",
    "круговые H ≤ 3000 км, i > 52°",
    "H ≥ 3000 км, включая ГСО и ВЭО",
)


@dataclass(frozen=True)
class Table:
    id: str
    source: str
    kind: str
    mode: str
    first_page: int
    counts: tuple[int, ...]  # printed rows per page including any duplicates
    labels: tuple[str, ...]

    @property
    def pages(self) -> range:
        return range(self.first_page, self.first_page + len(self.counts))


def orbit_labels(source: str, part: int) -> tuple[str, ...]:
    if part in ELLIPSES:
        return tuple(
            f"Ha={apogee} км, Hp={perigee} км, i=63°, ω={angle}°"
            for apogee, perigee in ELLIPSES[part]
            for angle in (0, 45, 90)
        )
    sep = source == "sep"
    inclination = (51.6, 98) if sep else (30, 60)
    heights = [400, 600, 800, 1000, 1500 if sep else 1700, 2000, 2500, 3000]
    heights.extend([4000, 5000, 6000, 8000, 10000, 15000, 20000, 30000])
    if (sep and part == 2) or (not sep and part == 1):
        heights.insert(2, 700)
    if part == 1:
        heights.append(36000)
    exceptions = {700: "98", 36000: "0–5"}
    return tuple(f"H={h} км, i={exceptions.get(h, inclination[part - 1])}°" for h in heights)


def tables() -> Iterator[Table]:
    # К: only the spectral tables .1–.4; .5–.8 contain absorbed dose.
    for section, (page, source, kind, groups) in enumerate(
        (
            (145, "erb", "electron", ((24,), (24,), (24,), (24,))),
            (153, "erb", "proton", ((17, 21), (24, 14), (38,), (38,))),
            (163, "sep", "proton", ((21, 20), (29, 12), (41,), (41,))),
        ),
        1,
    ):
        for part, counts in enumerate(groups, 1):
            yield Table(
                f"К.{section}.{part}",
                source,
                kind,
                "fluence",
                page,
                counts,
                orbit_labels(source, part),
            )
            page += len(counts)

    # Л: within each orbit group, first СКЛ, then ГКЛ; in each group of four,
    # proton energy (daily, peak), then ТЗЧ LET (daily, peak).
    page = 173
    for region, region_counts in enumerate(
        (
            ((13, 25, 3), (21, 20), (25, 24), (25, 24), (22, 25), (25, 24), (26, 24), (25, 25)),
            ((21, 20), (24, 17), (25, 24), (25, 24), (22, 25), (24, 25), (25, 25), (25, 25)),
            (
                (19, 22),
                (24, 17),
                (24, 22),
                (24, 21),
                (21, 24, 3),
                (24, 24),
                (24, 24, 2),
                (24, 24, 2),
            ),
        ),
        1,
    ):
        for index, counts in enumerate(region_counts):
            group, slot = divmod(index, 4)
            yield Table(
                f"Л.{region}.{group + 1}.{slot + 1}",
                ("sep", "gcr")[group],
                "proton" if slot < 2 else "hze_let",
                ("daily", "peak")[slot % 2],
                page,
                counts,
                (REGIONS[region - 1],) * len(DEPTHS),
            )
            page += len(counts)
    for part in range(1, 13):
        height = (400, 800, 1500, 3000, 7000, None)[(part - 1) // 2]
        orbit = "ВЭО" if height is None else f"H={height} км"
        if part == 10:
            orbit = "H=7000 (единица не указана)"
        counts = {1: (20, 17), 2: (22, 15), 10: (23, 9)}.get(part, (23, 14))
        yield Table(
            f"Л.4.{part}",
            "erb",
            "proton",
            "daily" if part % 2 else "peak",
            page,
            counts,
            (orbit,) * len(DEPTHS),
        )
        page += len(counts)


def parse_page(table: Table, page: int, text: str) -> list[list[str]]:
    if page not in table.pages:
        raise ValueError(f"{table.id}: unexpected page {page}")
    count = table.counts[page - table.first_page]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    header = "".join("".join(lines[:-count]).split())
    axis = "ЛПЭ,МэВ/(мг/см2)" if table.kind == "hze_let" else "Е,МэВ"
    marker = "Таблица" + table.id + "–" if page == table.first_page else "таблицы" + table.id + axis
    if marker not in header or re.search(r"\d[.,]\d+E", header):
        raise ValueError(f"{table.id}, p. {page}: misplaced table or extra rows")
    if table.mode != "fluence":
        depths = "".join(str(d).replace(".", ",") for d in DEPTHS)
        if not header.endswith(axis + "Толщиназащиты,г\uf0d7см-2" + depths):
            raise ValueError(f"{table.id}, p. {page}: axis or depth alignment")
    rows = [line.split() for line in lines[-count:]]
    for row in rows:
        if len(row) != 1 + len(table.labels) or not all(
            re.fullmatch(r"\d[.,]\d{2,3}E[+-]\d{1,2}", cell) for cell in row
        ):
            raise ValueError(f"{table.id}, p. {page}: damaged numerical row {row}")
    return rows


def spectra(
    table: Table, pages: dict[int, list[list[str]]], flagged: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[list[float]] = []
    flags: list[str] = []
    if table.id == "Л.4.10":
        flags.extend(["height_unit_not_printed", "last_energy_126_MeV"])
    for page in table.pages:
        for number, tokens in enumerate(pages[page], 1):
            row = [float(cell.replace(",", ".")) for cell in tokens]
            reason = None
            if table.id in ("Л.1.2.2", "Л.2.2.2") and row[0] == 50100:
                reason = "conflicting_50100_MeV_both_rows_excluded"
            if table.id == "Л.3.1.3" and page == 211 and number == 3:
                if row[0] != 0.501 or row != rows[-1]:
                    raise ValueError("Л.3.1.3: expected an identical repeated row")
                reason = "identical_0.501_LET_second_row_excluded"
            if reason:
                if reason not in flags:
                    flags.append(reason)
                flagged.append(
                    dict(id=table.id, page=page, row=number, x=row[0], y=row[1:], reason=reason)
                )
            elif row[0] <= 0 or (rows and row[0] <= rows[-1][0]):
                raise ValueError(f"{table.id}, p. {page}: unordered x")
            else:
                rows.append(row)
    x_unit = "MeV cm^2/mg" if table.kind == "hze_let" else "MeV"
    rate = {"fluence": "", "daily": " day^-1", "peak": " s^-1"}[table.mode]
    result = []
    for column, label in enumerate(table.labels):
        depth = None if table.mode == "fluence" else DEPTHS[column]
        result.append(
            dict(
                id=table.id,
                source=table.source,
                kind=table.kind,
                mode=table.mode,
                column=column,
                pages=list(table.pages),
                flags=flags,
                depth=depth,
                label=label if depth is None else f"{label}, d={depth:g} г/см²",
                x=[r[0] for r in rows],
                y=[r[column + 1] for r in rows],
                x_unit=x_unit,
                y_unit=f"cm^-2 ({x_unit})^-1{rate}",
            )
        )
    return result


def extract(path: Path) -> dict[str, Any]:
    if sha256(path.read_bytes()).hexdigest() != PDF:
        raise ValueError("Unrecognized PDF edition")
    from pypdf import PdfReader  # type: ignore[import-not-found]

    doc = PdfReader(path)
    series = []
    flagged: list[dict[str, Any]] = []
    digest = sha256()
    for table in tables():
        pages = {}
        for page in table.pages:
            # Six unnumbered leaves precede printed p. 1, with zero-based PDF indices.
            pages[page] = parse_page(table, page, doc.pages[page + 5].extract_text())
            for tokens in pages[page]:
                digest.update((f"{page}:" + ",".join(tokens) + "\n").encode())
        series.extend(spectra(table, pages, flagged))
    if digest.hexdigest() != ROWS:
        raise ValueError("Unexpected raw spectral rows; check PDF parser alignment")
    return dict(
        pdf_sha256=PDF,
        rows_sha256=digest.hexdigest(),
        series=series,
        flagged_rows=flagged,
        depth_unit="g/cm^2",
        fluence_years=10,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = extract(args.pdf)
    print(result["rows_sha256"])
    payload = json.dumps(result, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(sha256(payload).hexdigest())
