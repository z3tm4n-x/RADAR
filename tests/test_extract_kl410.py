"""Verify the extraction contract without distributing a copy of the source PDF."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts.extract_kl410 import DEPTHS, extract, parse_page, spectra, tables

TABLES = {t.id: t for t in tables()}


def test_edition_and_coverage() -> None:
    with pytest.raises(ValueError, match="edition"):
        extract(Path(__file__))
    assert len(TABLES) == len(list(tables())) == 48
    assert [page for t in tables() for page in t.pages] == [
        *range(145, 149),
        *range(153, 159),
        *range(163, 169),
        *range(173, 249),
    ]
    assert sum(len(t.labels) for t in tables()) == 3 * 46 + 36 * 9
    assert sum(sum(t.counts) * len(t.labels) for t in tables()) == 18778
    assert all(len(t.labels) == 9 for t in tables() if t.id.startswith("Л."))


def test_orbits_are_not_interchangeable() -> None:
    assert TABLES["К.1.1"].labels[2] == "H=700 км, i=98°"
    assert TABLES["К.1.1"].labels[-1] == "H=36000 км, i=0–5°"
    assert TABLES["К.2.2"].labels[4] == "H=1700 км, i=60°"
    assert TABLES["К.3.1"].labels[4] == "H=1500 км, i=51.6°"
    assert TABLES["К.3.2"].labels[2] == "H=700 км, i=98°"
    assert TABLES["К.3.3"].labels[3] == "Ha=250000 км, Hp=520 км, i=63°, ω=0°"
    assert TABLES["К.3.4"].labels[2] == "Ha=40000 км, Hp=600 км, i=63°, ω=90°"
    assert TABLES["Л.4.10"].counts == (23, 9)
    assert TABLES["Л.4.12"].labels[0] == "ВЭО"


def test_k_column_numbers_are_zero_based_after_energy() -> None:
    t = replace(TABLES["К.1.2"], counts=(1,))
    row = "5,00E-2 " + " ".join(f"{i},000E+01" for i in range(8))
    rows = parse_page(t, 146, f"Т а б л и ц а К . 1 . 2 –\n{row} " + "1,23E+02 " * 8)
    curves = spectra(t, {146: rows}, [])
    assert curves[4]["depth"] is None
    assert curves[4]["column"] == 4
    assert curves[4]["x"] == [0.05]
    assert curves[4]["y"] == [40]
    assert curves[4]["mode"] == "fluence"


LET_HEADER = (
    "Таблица Л.3.2.4 –\nЛПЭ, МэВ/(мг/см2) Толщина защиты, г\uf0d7см-2\n"
    "0,01 0,1 0,3 0,5 1,0 1,5 2,0 3,0 10,0\n"
)
LET_ROW = "1,00E-03 " + " ".join(f"{i}.12E-01" for i in range(9))


def test_let_and_depth_units_are_not_rescaled() -> None:
    t = replace(TABLES["Л.3.2.4"], counts=(1,))
    rows = parse_page(t, 222, LET_HEADER + LET_ROW)
    curves = spectra(t, {222: rows}, [])
    assert tuple(c["depth"] for c in curves) == DEPTHS
    c = curves[-1]
    assert (c["source"], c["mode"], c["kind"]) == ("gcr", "peak", "hze_let")
    assert (c["x"], c["x_unit"]) == ([0.001], "MeV cm^2/mg")
    assert (c["y"], c["y_unit"]) == ([0.812], "cm^-2 (MeV cm^2/mg)^-1 s^-1")


@pytest.mark.parametrize(
    "old,new",
    [
        ("3.2.4", "3.2.3"),
        ("0,5 1,0", "1,0 0,5"),
        ("мг", "г"),
        ("0.12E-01", ""),
        ("1,00E-03", "1,00E03"),
        ("2.12E-01", "NaN"),
        (LET_ROW, LET_ROW + "\n" + LET_ROW),
    ],
)
def test_reject_misaligned_or_damaged_rows(old: str, new: str) -> None:
    t = replace(TABLES["Л.3.2.4"], counts=(1,))
    with pytest.raises(ValueError):
        parse_page(t, 222, (LET_HEADER + LET_ROW).replace(old, new))


@pytest.mark.parametrize("name", ["Л.1.2.2", "Л.2.2.2"])
def test_do_not_guess_which_value_belongs_at_50100_mev(name: str) -> None:
    t = TABLES[name]
    a, b = t.pages
    flagged: list[dict[str, Any]] = []
    values = {
        a: [["5,01E+04"] + ["1,00E-02"] * 9, ["1,00E+00"] + ["1,00E-01"] * 9],
        b: [["3,98E+04"] + ["1,00E-06"] * 9, ["5,01E+04"] + ["1,00E-07"] * 9],
    }
    curves = spectra(t, values, flagged)
    assert all(c["x"] == [1, 39800] and c["flags"] for c in curves)
    assert [(r["page"], r["row"], r["x"], r["y"]) for r in flagged] == [
        (a, 1, 50100, [0.01] * 9),
        (b, 2, 50100, [1e-7] * 9),
    ]


def test_identical_let_row_kept_once_only_if_all_ordinates_match() -> None:
    t = TABLES["Л.3.1.3"]
    row = ["5,01E-01"] + ["1,00E+00"] * 9
    values = {210: [], 211: [["3,98E-01"] + ["1,20E+00"] * 9, row, row.copy()]}
    flagged: list[dict[str, Any]] = []
    curves = spectra(t, values, flagged)
    assert all(c["x"] == [0.398, 0.501] and c["flags"] for c in curves)
    assert [(r["page"], r["row"]) for r in flagged] == [(211, 3)]
    values[211][-1][-1] = "1,01E+00"
    with pytest.raises(ValueError, match="identical"):
        spectra(t, values, [])
    with pytest.raises(ValueError, match="unordered"):
        spectra(t, {210: [row, row], 211: []}, [])
