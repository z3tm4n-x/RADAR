"""Compare COSRAD archives, not RADAR. No inferred COSRAD implementation.

python -m scripts.check_cosrad_ratios410 out/cosrad.json
The input is the unchanged export of scripts.read_cosrad410. Pinned because
the printed precision and cutoff.txt plateau values refer to these files only.
"""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from math import exp
from pathlib import Path
from statistics import median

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


def check(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != EXPORT:
        raise ValueError("Expected the verified seven-capture COSRAD export")
    rows = [r for r in json.loads(raw)["series"] if r["depth"] is None]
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
    return dict(sha256=EXPORT, ratios=pairs, li_be_b_all_modes=light,
                gcr_peak_at_1_mev_per_nucleon=low, conditional_nek_floor_geo=floor,
                floor_over_observed_geo={z: value / low[GEO][z] for z, value in floor.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    print(json.dumps(check(parser.parse_args().export), allow_nan=False, indent=2))
