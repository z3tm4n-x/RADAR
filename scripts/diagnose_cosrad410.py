"""K46 only: compare native COSRAD statistics and first moments, not RADAR.

python -m scripts.diagnose_cosrad410 --archives outputs --output outputs/new.json
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from math import log
from pathlib import Path
from statistics import median

from radar.report_io import write_new_json_report
from scripts.read_cosrad410 import (
    ARCHIVE, CAPTURES, Capture, Record, _capture, _header, _rows,
)

# Digest of concatenated raw SHA256 digests in gd_x, sd_x, pd_x order.
DOSES = {"gcr": ("gd_x", "GCR"), "sep": ("sd_x", "SEP"), "erb": ("pd_x", "RB PROTON")}
PINS = {
    "capture_K46_01_GEO_P010": "7cbd73c13ae4ffa34ebdb0b7239b134c5d5aa8d46a067dd56981fa4195c0edc1",
    "capture_K46_02_HEO_P010": "e2e785db784f3f0b7b94f6983360b9851d92c8763da06127f1f3077e133a254f",
    "capture_K46_03_HEO_P001": "18250f3441357675db3c1804619d5e0cce56983e62051190a92124c58e4fec17",
    "capture_K46_04_HEO_P001_Y1": "7d0ac87ef2d50910a550c26ede0f835e9edcfbf7ce7cd84e3c59a7b2ef4cf627",
    "capture_K46_05_HEO_P010_Y1": "3e5ac77d3a933a72177b3ce2c72d786b2584e8a413fe83aaccb03fcf78ad2a50",
}


def _stats(values: list[float]) -> Record:
    if not values:
        return dict(n=0)
    return dict(n=len(values), min=min(values), median=median(values), max=max(values))


def _time(series: list[Record]) -> Record:
    result = {}
    for source, kind in sorted({(s["source"], s["kind"]) for s in series}):
        on_orbit = [s for s in series if (s["source"], s["kind"]) == (source, kind)]
        points: dict[tuple[str, int | None, float], dict[str, float]] = {}
        for s in on_orbit:
            for x, y in zip(s["x"], s["y"], strict=True):
                by_mode = points.setdefault((s["run"], s["z"], x), {})
                if s["mode"] in by_mode:
                    raise ValueError("Duplicate orbit point")
                by_mode[s["mode"]] = y
        if any(set(p) != {"daily", "peak", "fluence"} for p in points.values()):
            raise ValueError("Unpaired orbit labels or statistics")
        triples = [
            (p["daily"], p["peak"] * 86400, p["fluence"] / 3652.5)
            for p in points.values() if min(p.values()) > 0
        ]
        result[source + ":" + kind] = dict(
            n=len(points), all_zero=sum(max(p.values()) == 0 for p in points.values()),
            mixed_zero=sum(min(p.values()) == 0 < max(p.values()) for p in points.values()),
            daily_over_peak=_stats([d / p for d, p, m in triples]),
            daily_over_mean=_stats([d / m for d, p, m in triples]),
            nearer_peak=sum(abs(log(d / p)) < abs(log(d / m)) for d, p, m in triples),
            nearer_mean=sum(abs(log(d / p)) > abs(log(d / m)) for d, p, m in triples),
        )
    return result


def _moment(x: list[float], y: list[float]) -> float:
    """Linear trapezoids of L f(L) on printed support, in MeV/(mg day)."""
    pairs = list(zip(x, y, strict=True))
    if len(pairs) < 2 or any(a >= b for a, b in zip(x, x[1:])):
        raise ValueError("Invalid LET axis")
    return sum((b - a) * (a * u + b * v) / 2 for (a, u), (b, v) in zip(pairs, pairs[1:]))


def _compare_dose(case: Capture, raw: bytes, source: str, series: list[Record]) -> list[Record]:
    stem, title = DOSES[source]
    has_ion = source != "erb"
    width = 5 if has_ion else 4
    header = case.header(source) + [
        title + " ABSORBED DOSE RATE (orbital maximum) behind shielding",
        "1 col. - Shielding thickness [g/cm2]",
        "2 col. - Proton Dose rate [rad/day]",
        "3 col. - Neutron Dose rate [rad/day]",
        *(["4 col. - Ion Dose rate [rad/day]"] if has_ion else []),
        f"{width} col. - Dose rate sum [rad/day]",
    ]
    lines = raw.decode("ascii").splitlines()
    _header(lines, header)
    rows = _rows(lines[len(header):], len(case.depths), width)
    result = []
    for row, depth in zip(rows, case.depths, strict=True):
        if row[0] != depth:
            raise ValueError("Unexpected dose column depth")
        (s,) = (
            r for r in series if r["depth"] == depth and r["source"] == source
            and r["kind"].endswith("_let")
        )
        if s["mode"] != "daily" or s["x_unit"] != "MeV cm2/mg" or s["y_factor"] != 1000:
            raise ValueError("Incompatible LET statistic or scale")
        support = [x for x, y in zip(s["x"], s["y"], strict=True) if y > 0]
        moment = _moment(s["x"], s["y"])
        dose = moment * 1.602176634e-5
        p, n, h = row[1], row[2], row[3] if has_ion else 0
        result.append(dict(
            run=s["run"], source=source, depth=depth, let_file=s["file"], dose_file=stem + ".txt",
            let_range=[s["x"][0], s["x"][-1]],
            positive_range=[min(support), max(support)] if support else None,
            moment_mev_per_mg_day=moment, dose_rad_per_day=dose,
            printed_rad_per_day=dict(proton=p, neutron=n, ion=h if has_ion else None, total=row[-1]),
            over_charged=dose / (p + h) if p + h else None,
            over_ion=dose / h if h else None, over_proton=dose / p if p else None,
            over_reported_total=dose / row[-1] if row[-1] else None,
        ))
    return result


def diagnose(archives: Path) -> Record:
    runs = {}
    orbit, doses = [], []
    for run, pin in PINS.items():
        folder = archives / ARCHIVE / run
        case, spectral_pin = CAPTURES[run]
        _, series = _capture(folder, case, spectral_pin)
        raw = {stem + ".txt": (folder / (stem + ".txt")).read_bytes() for stem, _ in DOSES.values()}
        hashes = {name: sha256(value).hexdigest() for name, value in raw.items()}
        if sha256(bytes.fromhex("".join(hashes.values()))).hexdigest() != pin or case.years != 10:
            raise ValueError(f"{run}: unexpected dose files or duration")
        for src, (stem, _) in DOSES.items():
            doses.extend(_compare_dose(case, raw[stem + ".txt"], src, series))
        incident = [s for s in series if s["depth"] is None]
        orbit.extend(incident)
        runs[run] = dict(dose_sha256=hashes, spectral_pin=spectral_pin, time=_time(incident))

    return dict(
        runs=runs, time_all=_time(orbit), dose_rows=doses,
        dose_ratios={
            src: {
                key: _stats([r[key] for r in doses if r["source"] == src and r[key] is not None])
                for key in ("over_charged", "over_ion", "over_proton", "over_reported_total")
            }
            for src in DOSES
        },
        method=[
            "K46 pooled by printed orbital energy, run and Z. Repeated inputs are not independent.",
            "D = maximal orbit(al) per day, P = peak per second x 86400, M = fluence / 3652.5. "
            "365.25 d/y is a diagnostic convention, not a COSRAD constant.",
            "D/P, D/M and absolute log-distance comparisons require three positive values. "
            "Proximity does not identify a statistic.",
            "L in MeV cm2/mg, differential y per unit L per cm2 per day. Linear trapezoids of "
            "L*y(L) over printed nodes only. 1 MeV/mg = 1.602176634e-13 J / 1e-6 kg = "
            "1.602176634e-5 rad. Ratios divide by printed components or total; null if undefined.",
            "Charged = proton + ion, or proton alone for pRB. Consistency check, not proof "
            "of species, particle origin, material, quadrature or a validated dose model.",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archives", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    write_new_json_report(args.output, diagnose(args.archives))
