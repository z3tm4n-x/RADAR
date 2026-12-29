"""Compare COSRAD archives, not RADAR. No inferred COSRAD implementation.

python -m scripts.check_cosrad_ratios410 out/cosrad.json
The input is the unchanged export of scripts.read_cosrad410. Pinned because
the printed precision and cutoff.txt plateau values refer to these files only.
"""

import argparse
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from math import exp
from pathlib import Path
from statistics import median

import numpy as np

EXPORT = "c6645386cdb048e5adba20538df8bdccbfbed2bd344392c05e8bacfa61f254f7"
LOW, HIGH = "cosrad_1600_20261214", "capture_002_equatorial"
GEO, HEO = "capture_K46_01_GEO_P010", "capture_K46_02_HEO_P010"
# Last three entries of each cutoff.txt. Test their ratios, do not fit them.
PLATEAU = {LOW: .799, HIGH: .995, GEO: .995, HEO: .973}


def bounds(value):
    """Enclose a positive ordinate printed to three significant digits, nearest."""
    d = Decimal(str(value))
    half = Decimal(5).scaleb(d.adjusted() - 3)
    # The predecessor of 1.00E+n is 9.99E+(n-1), not 9.90E+(n-1).
    lower_half = half / 10 if d == Decimal(1).scaleb(d.adjusted()) else half
    return d - lower_half, d + half


def compare(rows, source, first, second, mode):
    """Intersect the intervals for a common positive scale, pairing by Z and energy."""
    def orbit(run):
        return {(r["z"] or 1, e): y for r in rows
                if (r["source"], r["run"], r["mode"]) == (source, run, mode)
                for e, y in zip(r["x"], r["y"], strict=True)}

    a, b = orbit(first), orbit(second)
    if a.keys() != b.keys() or len(a) != (92 * 50 if source == "gcr" else 28 * 42):
        raise ValueError(f"{source} {mode}: unmatched printed labels")
    ratios = []
    lo, hi = Decimal(0), Decimal("Infinity")
    both = one = 0
    for key, x in a.items():
        y = b[key]
        if x == 0 or y == 0:
            both += x == y
            one += x != y
            continue
        ratios.append(x / y)
        xl, xh = bounds(x)
        yl, yh = bounds(y)
        lo, hi = max(lo, xl / yh), min(hi, xh / yl)
    plateau = PLATEAU[first] / PLATEAU[second]
    return dict(pairs=len(a), both_zero=both, one_zero=one, positive=len(ratios),
                median=median(ratios), plateau_ratio=plateau,
                common_interval=[float(lo), float(hi)] if not one and lo <= hi else None,
                compatible_with_plateau=not one and float(lo) <= plateau <= float(hi))


def normalized_cutoff(table, rigidity):
    """Diagnostic only: log-log on positive nodes; never extend the upper edge."""
    x, y = table.T
    if (not np.isfinite(table).all() or np.any(x <= 0) or np.any(np.diff(x) <= 0)
            or np.any(np.diff(y) < 0) or y[0] != 0 or y[-1] <= 0):
        raise ValueError("Invalid cutoff.txt")
    positive = y > 0
    return np.exp(np.interp(np.log(rigidity), np.log(x[positive]), np.log(y[positive]),
                            left=-np.inf, right=np.nan)) / y[-1]


def sep_access(data, archives):
    """Test a hypothesis about the two maximum products, not a RADAR operator."""
    from scripts.check_sep_orbit410 import ACTIVE, AQ, p2
    from scripts.read_cosrad410 import ARCHIVE

    details, errors = {}, []
    for run, capture in data["runs"].items():
        if run == HIGH:  # Mixed archive: the SEP files belong to a different mission.
            continue
        folder = archives / run if run == LOW else archives / ARCHIVE / run
        raw = (folder / "cutoff.txt").read_bytes()
        if sha256(raw).hexdigest() != capture["sha256"]["cutoff.txt"]:
            raise ValueError(f"{run}: cutoff does not match the capture")
        table = np.loadtxt(BytesIO(raw), skiprows=6)
        columns = {(r["z"] or 1, r["mode"]): r for r in data["series"]
                   if r["source"] == "sep" and r["depth"] is None and r["run"] == run}
        closed = pairs = 0
        for z in ACTIVE:
            peak, daily, fluence = (columns[z, mode] for mode in ("peak", "daily", "fluence"))
            if not peak["x"] == daily["x"] == fluence["x"]:
                raise ValueError("Different energy axes")
            p, d, f = (np.array(r["y"]) for r in (peak, daily, fluence))
            if np.any(p <= 0) or not np.array_equal(d == 0, f == 0):
                raise ValueError(f"{run}, Z={z}: unexpected peak or zero mask")
            r = AQ[z] * np.sqrt(p2(np.array(peak["x"]))) / 1000
            expected = normalized_cutoff(table, r)
            valid = np.isfinite(expected)
            if not np.array_equal(expected[valid] == 0, d[valid] == 0):
                raise ValueError(f"{run}, Z={z}: different cutoff mask")
            errors.extend(abs(d[valid] / (86400 * p[valid]) - expected[valid]))
            closed += int(np.count_nonzero(d == 0))
            pairs += len(d)
        details[run] = dict(pairs=pairs, daily_and_fluence_zero=closed)
    return dict(runs=details, compared=len(errors), max_abs=float(max(errors)),
                median_abs=float(median(errors)))


def check(path, archives=None):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != EXPORT:
        raise ValueError("Expected the verified seven-capture COSRAD export")
    data = json.loads(raw)
    rows = [r for r in data["series"] if r["depth"] is None]
    pairs = {}
    for src, a, b in (("gcr", LOW, HIGH), ("gcr", HEO, GEO), ("sep", HEO, GEO)):
        pairs[f"{src} {a}/{b}"] = {m: compare(rows, src, a, b, m) for m in ("peak", "fluence")}

    # At 1 MeV/u the energy power is unity. Under V.2, Q=Z, W>=0 and a
    # constant peak factor, even NEK alone would be at least this large.
    low = {}
    for r in rows:
        z = r["z"]
        if r["source"] == "gcr" and r["mode"] == "peak" and z in (26, 27, 28):
            values = low.setdefault(r["run"], {})
            values[z] = r["y"][r["x"].index(1.)]
    floor = {z: PLATEAU[GEO] * 0.00023 * exp(-.18 * z) for z in (27, 28)}
    light = {}
    for src in ("sep", "gcr"):
        columns = [r["y"] for r in rows if r["source"] == src and r["z"] in (3, 4, 5)]
        light[src] = dict(columns=len(columns), samples=sum(map(len, columns)),
                          positive=sum(y > 0 for col in columns for y in col))
    result = dict(sha256=EXPORT, ratios=pairs, li_be_b_all_modes=light,
                gcr_peak_at_1_mev_per_nucleon=low, conditional_nek_floor_geo=floor,
                floor_over_observed_geo={z: value / low[GEO][z] for z, value in floor.items()})
    if archives is not None:
        result["sep_access"] = sep_access(data, archives)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--archives", type=Path, help="Also test the original SEP cutoff tables")
    args = parser.parse_args()
    print(json.dumps(check(args.export, args.archives), allow_nan=False, indent=2))
