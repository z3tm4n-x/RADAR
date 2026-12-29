"""Strict, read-only replay of archived COSRAD spectra for 4.10 (no EXE).

python -m scripts.read_cosrad410 --archives outputs --output outputs/new.json

The archive root contains cosrad_reference_20261030 and cosrad_1600_20261214.
No interpolation, 4pi, mission multiplier, bin reconstruction or missing zeroes.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
from statistics import median
from typing import Any

from radar.report_io import write_new_json_report
from radar.validation.cosrad_gcr_text import parse_cosrad_gcr_text

Record = dict[str, Any]
DEPTHS = (0.01, 0.0316, 0.1, 0.316, 1.0, 3.0, 10.0, 31.6, 100.0)
ARCHIVE = "cosrad_reference_20261030"
LOW = "cosrad_1600_20261214"
EQUATORIAL = "capture_002_equatorial"
FILES = (
    "cutoff.txt", "ef.txt", "ef_x.txt", "gfn.txt", "gfx.txt", "gfxm.txt",
    "gl_x.txt", "gn_x.txt", "gp_x.txt", "orbit.txt", "pf.txt", "pl_x.txt",
    "pn_x.txt", "pp_x.txt", "sfn.txt", "sfx.txt", "sfxm.txt", "sl_x.txt",
    "sn_x.txt", "sp_x.txt", "tab_shld.dat",
)


@dataclass(frozen=True)
class Capture:
    apogee_km: int
    perigee_km: int
    inclination_deg: float
    start_cycle_year: int
    probability: float | None
    years: int = 10
    parity: str = "odd"
    protected_mode: str = "daily"
    argument_deg: float = 0.0
    activity: str = "mean"

    @property
    def depths(self) -> tuple[float, ...]:
        return DEPTHS[:1] if self.apogee_km == 35786 else DEPTHS

    def orbit(self) -> list[str]:
        return [
            f"Apogee = {self.apogee_km} km.", f"Perigee = {self.perigee_km} km.",
            f"Inclination = {self.inclination_deg:.1f} deg.",
            f"Argument of perigee = {self.argument_deg:.1f} deg.",
        ]

    def header(self, source: str) -> list[str]:
        flight = f"Flight time = {self.years} year(s)"
        activity = f"Solar cycle - {self.activity}"
        if source == "sep":
            return self.orbit() + [
                f"Start = {self.start_cycle_year} year", flight,
                f"Probability = {self.probability:.3f}", activity,
            ]
        return [
            f"Start year (from begining of solar cycle) = {self.start_cycle_year} year", flight,
            *([f"Solar cycle number - {self.parity}", activity] if source == "gcr"
              else [f"Activity of solar cycle - {self.activity}"]),
            *self.orbit(),
        ]


# SHA256 of the concatenated raw SHA256 digests, in FILES order. Includes
# excluded files in the mixed equatorial capture to pin the observed mismatch.
CAPTURES = {
    "capture_K46_01_GEO_P010": (
        Capture(36000, 36000, 0, 7, 0.1),
        "e037a1829b8772c2c999e31d29a646550e92c16d7b12ab36bcc36a11b515ec96",
    ),
    "capture_K46_02_HEO_P010": (
        Capture(40000, 600, 63, 7, 0.1),
        "c6b29e5884dcd19e25d4e183ff5390a5b72cc2e8a54aa837cb53f9bf90ec9d96",
    ),
    "capture_K46_03_HEO_P001": (
        Capture(40000, 600, 63, 7, 0.01),
        "8d8844212579c347b4af660290603310d8278e06e5e826d1cb93f01cd8c5b8be",
    ),
    "capture_K46_04_HEO_P001_Y1": (
        Capture(40000, 600, 63, 1, 0.01),
        "c3e670f0a476eef38fbd11313a7e83cfd32a71956644028e34f56070e25984be",
    ),
    "capture_K46_05_HEO_P010_Y1": (
        Capture(40000, 600, 63, 1, 0.1),
        "18f20eb59813752cde9a2481289891f476e7e3708565da8ef5dbc1893cff18b9",
    ),
    LOW: (
        Capture(1600, 1600, 0, 1, 0.1, 1, "even"),
        "9ff9d8b458f675a0495b6e2320f1cf358c0885f2b97823d8ce7ec1f4cddcfe50",
    ),
    EQUATORIAL: (
        Capture(35786, 35786, 0, 1, None, 1, "even", "peak"),
        "49cfee175b126f762fc1766e9aa4e9ac00c31348bcd26be8ac60ae0e59172565",
    ),
}


def _header(lines: list[str], expected: list[str]) -> None:
    if len(lines) < len(expected):
        raise ValueError("Truncated header")
    for i, wanted in enumerate(expected):
        observed = " ".join(lines[i].replace("=", " = ").split())
        if observed != wanted:
            raise ValueError(f"Unexpected header at line {i + 1}: {observed!r}, want {wanted!r}")


def _number(token: str) -> float:
    if not re.fullmatch(r"[0-9]\.[0-9]{2,4}E[+-][0-9]{4}", token):
        raise ValueError(f"Invalid printed number: {token!r}")
    value = float(token)
    if not isfinite(value) or (value == 0 and any(c in "123456789" for c in token.split("E")[0])):
        raise ValueError(f"Out-of-range number: {token!r}")
    return value


def _rows(lines: list[str], n: int, width: int) -> list[tuple[float, ...]]:
    if len(lines) != n:
        raise ValueError(f"Expected {n} data rows, found {len(lines)}")
    rows: list[tuple[float, ...]] = []
    for i, line in enumerate(lines, start=1):
        tokens = line.split()
        if len(tokens) != width:
            raise ValueError(f"Expected {width} fields in row {i}")
        values = tuple(map(_number, tokens))
        if values[0] <= (rows[-1][0] if rows else 0):
            raise ValueError(f"Non-positive or unordered axis at row {i}")
        rows.append(values)
    return rows


ORBIT_MODES = {"fn": "fluence", "fx": "daily", "fxm": "peak"}
TIME = {"fluence": "", "daily": "*day", "peak": "*s"}
STAT = {"fluence": "FLUENCE", "daily": "Maximal orbital FLUX", "peak": "Maximal peak FLUX"}
LET = "MeV/(g/cm2)"
NUCLEON = "MeV/nuclon"
SEP_SIGN = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni"


def _series(
    source: str, kind: str, mode: str, raw_x: str, raw_y: str, column: int,
    rows: list[tuple[float, ...]], *, depth: float | None = None,
    label: str | None = None, z: int | None = None,
) -> Record:
    # dN/d(L/1000) = 1000 dN/dL. For the H column A=1 exactly.
    let = raw_x == LET
    axis = "MeV cm2/mg" if let else "MeV/nucleon" if kind == "ion" else "MeV"
    x = [r[0] / 1000 if let else r[0] for r in rows]
    y = [r[column - 1] * (1000 if let else 1) for r in rows]
    if not all(map(isfinite, y)) or not x or x[0] <= 0:
        raise ValueError("Invalid converted values")
    return dict(
        source=source, kind=kind, mode=mode, depth=depth, column=column,
        z=z, native_label=label, x=x, y=y, positive=sum(v > 0 for v in y),
        x_unit=axis, y_unit=f"1/(({axis})*cm2{TIME[mode]})",
        raw_x_unit=raw_x, raw_y_unit=raw_y, x_factor=0.001 if let else 1,
        y_factor=1000 if let else 1,
    )


def _orbit(case: Capture, stem: str, raw: bytes) -> list[Record]:
    lines = raw.decode("ascii").splitlines()
    if stem in ("pf", "ef"):
        kind = "proton" if stem == "pf" else "electron"
        units = [f"{kind}s/(MeV*cm2{TIME[m]})" for m in ORBIT_MODES.values()]
        _header(lines, case.header("erb") + [
            f"RB {kind.upper()} SPECTRUM in orbit", "1 col. - Energy [MeV]",
            *(f"{i} col. - {STAT[m]} [{units[i-2]}]" for i, m in enumerate(ORBIT_MODES.values(), 2)),
        ])
        rows = _rows(lines[12:], 38 if stem == "pf" else 24, 4)
        return [
            _series("erb", kind, mode, "MeV", units[i - 2], i, rows)
            for i, mode in enumerate(ORBIT_MODES.values(), 2)
        ]

    source = "gcr" if stem.startswith("g") else "sep"
    mode = ORBIT_MODES[stem[1:]]
    unit = f"particles/({NUCLEON}*cm2{TIME[mode]})"
    title = STAT[mode].replace("orbital", "orbit")
    species = "GCR PARTICLE" if source == "gcr" else "SEP"
    _header(lines, case.header(source) + [f"{species} SPECTRUM in orbit", f"{title} [{unit}]"])
    if source == "gcr":
        gcr = parse_cosrad_gcr_text(raw)
        labels = gcr.native_ion_labels
        rows = [
            (x, *vals) for x, vals in zip(
                gcr.energies_mev_per_nucleon, gcr.values_by_energy_z1_to_92, strict=True
            )
        ]
    else:
        labels = tuple(f"{z}{s}".ljust(9, "*") for z, s in enumerate(SEP_SIGN.split(), 1))
        _header(lines[10:], ["1 col. - Energy [MeV/nuclon]", "2-29 col. " + " ".join(labels)])
        rows = _rows(lines[12:], 42, 29)
    if labels[0] != "1H*******":
        raise ValueError("Not a hydrogen column")
    return [
        _series(source, "proton" if z == 1 else "ion", mode, NUCLEON, unit, z + 1, rows,
                label=label, z=z if z > 1 else None)
        for z, label in enumerate(labels, 1)
    ]


# The pRB tag identifies the source, not a pure primary proton LET spectrum.
SHIELDED = {
    "gp_x": ("gcr", "proton", "GCR PROTON", 57),
    "gn_x": ("gcr", "neutron", "GCR NEUTRON", 57),
    "gl_x": ("gcr", "hze_let", "GCR LET", 51),
    "sp_x": ("sep", "proton", "SOLAR PROTON", 50),
    "sn_x": ("sep", "neutron", "SOLAR NEUTRON", 50),
    "sl_x": ("sep", "hze_let", "SEP LET", 59),
    "pp_x": ("erb", "proton", "RB PROTON", 46),
    "pn_x": ("erb", "neutron", "RB NEUTRON", 46),
    "pl_x": ("erb", "proton_let", "pRB LET", 59),
    "ef_x": ("erb", "electron", "RB ELECTRON", 24),
}


def _protected(case: Capture, stem: str, raw: bytes) -> list[Record]:
    lines = raw.decode("ascii").splitlines()
    source, kind, title, n = SHIELDED[stem]
    if stem in ("pp_x", "pn_x"):
        n = {36000: 21, 1600: 0}.get(case.apogee_km, n)
    mode, depths = case.protected_mode, case.depths
    axis, quantity, species = (
        (LET, "LET", "particles") if kind.endswith("_let") else ("MeV", "Energy", kind + "s")
    )
    unit = f"{species}/({axis}*cm2{TIME[mode]})"
    header = case.header(source) + [
        title + " SPECTRUM behind shielding", f"{STAT[mode]} [{unit}]",
        f"1 col. - {quantity} [{axis}]",
    ]
    _header(lines, header)
    for i, d in enumerate(depths):
        j = i + len(header)
        prefix = f"{i + 2} col. - shielding= "
        if j >= len(lines) or not lines[j].startswith(prefix) or _number(lines[j][len(prefix):]) != d:
            raise ValueError(f"Incorrect shield declaration, expected {d} at column {i + 2}")
    padding = int(stem == "ef_x")
    rows = _rows(lines[len(header) + len(depths):], n, len(depths) + 1 + padding)
    if padding and any(row[-1] != 0 for row in rows):
        raise ValueError("Nonzero undeclared electron field")
    if not rows:
        return []
    return [
        _series(source, kind, mode, axis, unit, i, rows, depth=d, label=title)
        for i, d in enumerate(depths, 2)
    ]


def _scale(series: list[Record], years: int) -> list[Record]:
    """Scale check only; same printed H energies or explicitly rounded pf labels."""
    diagnostics = []
    for r in series:
        if r["depth"] != 0.01 or r["kind"] != "proton":
            continue
        source = r["source"]
        orbit = {
            s["mode"]: dict(zip(s["x"], s["y"], strict=True)) for s in series
            if s["source"] == source and s["depth"] is None and s["kind"] == "proton"
        }
        incident = {}
        for e, value in orbit["daily"].items():
            label = float(f"{e:.3g}") if source == "erb" else e
            if label in incident:
                raise ValueError("Nonunique orbital energy label")
            incident[label] = (e, value, orbit["peak"][e], orbit["fluence"][e])
        points = []
        for label, y in zip(r["x"], r["y"], strict=True):
            if not 100 <= label <= 1000 or label not in incident:
                continue
            e, daily, peak, fluence = incident[label]
            if min(daily, peak, fluence) <= 0:
                continue
            protected_per_day = y * (86400 if r["mode"] == "peak" else 1)
            points.append(dict(
                mev=label, orbit_mev=e, protected_per_day=protected_per_day,
                over_daily=protected_per_day / daily,
                over_peak_times_86400=protected_per_day / (peak * 86400),
                over_fluence_per_day=protected_per_day / (fluence / (365.25 * years)),
            ))
        diagnostics.append(dict(
            source=source, mode=r["mode"], n=len(points), points=points,
            ratios={
                key: dict(min=min(vals), median=median(vals), max=max(vals))
                for key in ("over_daily", "over_peak_times_86400", "over_fluence_per_day")
                if (vals := [p[key] for p in points])
            },
        ))
    return diagnostics


def _capture(folder: Path, case: Capture, pin: str) -> tuple[Record, list[Record]]:
    data = {name: (folder / name).read_bytes() for name in FILES}
    hashes = {name: sha256(raw).hexdigest() for name, raw in data.items()}
    if sha256(bytes.fromhex("".join(hashes.values()))).hexdigest() != pin:
        raise ValueError(f"{folder.name}: archive does not match pinned bytes")
    for name in ("orbit.txt", "cutoff.txt"):
        _header(data[name].decode("ascii").splitlines(), case.orbit())
    shields = data["tab_shld.dat"].decode("ascii").split()
    if shields[0] != str(len(case.depths)) or tuple(map(float, shields[1:])) != case.depths:
        raise ValueError(f"{folder.name}: unexpected tab_shld.dat")
    series = []
    excluded = {}
    for name, raw in data.items():
        if name in ("orbit.txt", "cutoff.txt", "tab_shld.dat"):
            continue
        if folder.name == EQUATORIAL and not name.startswith("g"):
            excluded[name] = (
                "Unverified electron selection; ef_x also labels eight unused depths as zero"
                if name.startswith("e") else "Stale 36000 km / 10 year case, not 35786 km / 1 year"
            )
            continue
        stem = Path(name).stem
        try:
            parser = _protected if stem in SHIELDED else _orbit
            rows = parser(case, stem, raw)
        except ValueError as exc:
            raise ValueError(f"{folder.name}/{name}: {exc}") from exc
        if not rows:
            excluded[name] = "Header only: no data rows, NOT a zero spectrum"
        for row in rows:
            series.append(dict(row, run=folder.name, file=name))
    audit = dict(
        scenario=asdict(case), depths_g_cm2=case.depths, sha256=hashes, combined_sha256=pin,
        excluded=excluded, scale_check=_scale(series, case.years),
    )
    return audit, series


def extract(archives: Path) -> Record:
    runs = {}
    series = []
    for run, (case, pin) in CAPTURES.items():
        folder = archives / run if run == LOW else archives / ARCHIVE / run
        runs[run], rows = _capture(folder, case, pin)
        series.extend(rows)
    return dict(
        runs=runs, series=[r for r in series if r["kind"] != "neutron"],
        secondary=[r for r in series if r["kind"] == "neutron"],
        scale_check_policy=(
            "Protected 0.01 g/cm2 protons, 100..1000 MeV. Match printed energies "
            "(pf orbital label rounded to 3 significant digits), positive denominators only. "
            "365.25 d/y is a diagnostic convention, not a COSRAD constant."
        ),
        limitations=[
            "Diagnostic only; hash and header agreement do not identify the internal algorithm.",
            "Daily = Maximal orbit(al) FLUX/day, neither peak/s nor mission average.",
            "Native H taken as A=1. Ion labels retained literally, identified by printed Z.",
            "hze_let denotes GCR/SEP LET, proton_let denotes pRB LET; particle mix, "
            "secondary contributions and target not specified in spectrum headers.",
            "GEO K46 pp_x/pn_x end at 1.26 MeV, not extrapolated to HEO's 398 MeV.",
            "Printed zeroes retained; they are not evidence of physical absence.",
            "ef_x alone contains an extra unlabelled field 11: verified zero and excluded.",
        ],
        inventory_exclusions={
            "capture_001_actual_inclination_51p6": "Inclined 35786 km, not equatorial; mixed files",
            "run_base": "Pre-existing working files, not a verified capture",
            "run_K46": "Working copy; selected files duplicate capture_K46_05_HEO_P010_Y1",
            "run_001_gcr_geo_cycle1": "Working copy; selected files duplicate capture_002_equatorial",
            "cosrad_geo11": "Separate annual GCR-only series; Y01 overlaps equatorial case",
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archives", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    options = cli.parse_args()
    write_new_json_report(options.output, extract(options.archives))
