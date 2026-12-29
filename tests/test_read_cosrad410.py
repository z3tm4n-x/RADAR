"""COSRAD archive-independent format checks and optional real capture replay."""

from pathlib import Path

import pytest

from scripts import read_cosrad410 as cr


def _let() -> bytes:
    lines = [
        "Start year (from begining of solar cycle) =1 year",
        "Flight time=1 year(s)",
        "Solar  cycle number - even",
        "Solar cycle - mean",
        "Apogee = 35786 km.",
        "Perigee = 35786 km.",
        "Inclination = 0.0 deg.",
        "Argument of perigee = 0.0 deg.",
        "GCR LET SPECTRUM behind shielding",
        "Maximal peak FLUX [particles/(MeV/(g/cm2)*cm2*s)]",
        "1 col. - LET [MeV/(g/cm2)]",
        "2 col. - shielding= 1.00E-0002",
    ]
    for i in range(1, 52):
        x = f"{i / 10:.2f}"
        lines.append(f" {x}E+0001 3.20E-0002")
    return "\r\n".join(lines).encode("ascii")


def test_let_density_rescaled_with_axis() -> None:
    (row,) = cr._protected(cr.CAPTURES[cr.EQUATORIAL][0], "gl_x", _let())
    assert (row["mode"], row["depth"], row["kind"]) == ("peak", 0.01, "hze_let")
    assert row["x"][0] == 0.001 and row["y"][0] == 32
    assert row["x"][0] * row["y"][0] == pytest.approx(0.032)
    assert row["raw_y_unit"] == "particles/(MeV/(g/cm2)*cm2*s)"


@pytest.mark.parametrize(("old", "new"), [
    (b"35786", b"36000"),
    (b"even", b"odd"),
    (b"peak", b"orbital"),
    (b"*s)", b"*day)"),
    (b"1.00E-0002", b"1.00E-0001"),
    (b"2 col.", b"3 col."),
    (b"3.20E-0002", b"3.20E-0002 0.00E+0000"),
    (b"3.20E-0002", b"-3.20E-0002"),
    (b"3.20E-0002", b"3.20E-0999"),
    (b"3.20E-0002", b"NaN"),
    (b"0.20E+0001", b"0.10E+0001"),
    (b"\r\n 5.10E+0001 3.20E-0002", b""),
])
def test_reject_corrupt_or_stale_table(old: bytes, new: bytes) -> None:
    assert old in _let()
    with pytest.raises(ValueError):
        cr._protected(cr.CAPTURES[cr.EQUATORIAL][0], "gl_x", _let().replace(old, new))


def test_real_archive_replay() -> None:
    archives = Path(__file__).resolve().parents[1] / "outputs"
    if not (archives / cr.ARCHIVE).exists() and archives.parent.parent.name == "outputs":
        archives = archives.parent.parent
    if not (archives / cr.ARCHIVE).exists() or not (archives / cr.LOW).exists():
        pytest.skip("Optional private COSRAD archives are not installed")
    report = cr.extract(archives)
    rows = report["series"]
    assert len(rows) == 2843 and len(report["secondary"]) == 154
    keys = [(s["run"], s["source"], s["mode"], s["kind"], s["z"], s["depth"]) for s in rows]
    assert len(set(keys)) == len(keys)
    assert {s["source"] for s in rows if s["run"] == cr.EQUATORIAL} == {"gcr"}
    assert "pp_x.txt" in report["runs"][cr.LOW]["excluded"]
    assert not any(s["run"] == cr.LOW and s["file"] == "pp_x.txt" for s in rows)
    for run, audit in report["runs"].items():
        if run.startswith("capture_K46_"):
            diag = {d["source"]: d for d in audit["scale_check"]}
            assert diag["gcr"]["n"] == diag["sep"]["n"] == 11
            assert diag["gcr"]["ratios"]["over_daily"] == dict(min=1, max=1, median=1)
            assert diag["sep"]["ratios"]["over_daily"]["min"] > 0.99
            assert diag["sep"]["ratios"]["over_daily"]["max"] < 1.01
            assert all(s["mode"] == "daily" for s in rows if s["depth"] and s["run"] == run)
