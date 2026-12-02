"""Batch conditional CSDA intervals: all retained primary ions, Al path, electronic Si LET.

Only the fixed positive-energy CATIMA law is continued below the table. Native range()
does not define the range to rest. No production table is written or release gate opened.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import exp, isclose, isfinite, log, log1p, sqrt
from pathlib import Path
from typing import Any

import check_catima_he_subfloor_model as he
import generate_catima_candidate as native

THRESHOLDS = (0, 1, 5, 10, 20, 40, 60, 100)
TAIL = 1e-14  # keV per literal source A; integrate the missing endpoint analytically
MARGIN = 1e-10  # numerical outward allowance, not a physical uncertainty
VF = {13: .90519, 14: .97411}  # atima_vfermi[Zt-1], pinned src/srim.cpp
EXPECTED_Z = set(range(2, 84)) | {90, 92}


def max_relative_velocity(target: int) -> float:
    vf = VF[target]
    x = 10 / (25 * vf * vf)
    if not 0 < x < 1:
        raise ValueError("Not the low-velocity branch throughout.")
    # x=v^2 and 1+x(2/3-x/15) increases for 0<=x<1.
    vr = .75 * vf * (1 + x * (2 / 3 - x / 15))
    if vr >= 1:
        raise ValueError("Scaled target velocity can leave the constant yr branch.")
    return vr


@dataclass(frozen=True)
class Electronic:
    z: int
    target: int
    p: float
    scale: float

    def factor(self, u: float) -> float:
        if self.z == 2:
            return he.charge_factor(u, self.target)
        # yr=max(.13,Z^(-2/3)), so ionization and screening are constant;
        # only this positive nondecreasing multiplier of effective charge remains.
        b = max(0., log(u))
        f = 1 + (.18 + .0015 * self.target) / self.z**2 * exp(-(7.6 - b)**2)
        return f*f

    def __call__(self, u: float) -> float:
        if not isfinite(u) or not 0 < u <= 10:
            raise ValueError("Expected 0 < u <= 10 keV/A.")
        return self.scale * float(u**self.p) * self.factor(u)


def electronic(z: int, target: int, endpoint: float) -> Electronic:
    if z not in EXPECTED_Z or target not in VF or not isfinite(endpoint) or endpoint <= 0:
        raise ValueError("Invalid ion, target or stopping at the first table node.")
    max_relative_velocity(target)
    p = .45 if z == 2 else .35 if target == 14 and z <= 19 else .5
    unscaled = Electronic(z, target, p, 1.)
    return Electronic(z, target, p, endpoint / unscaled(10.))


@dataclass(frozen=True)
class Nuclear:
    k: float
    scale: float

    def parts(self, u: float) -> tuple[float, float]:
        # Each of these is separately monotone. Their ratio need not be!
        e = self.k*u
        return self.scale*log1p(1.1383*e), e + .01321*float(e**.21226) + .19593*sqrt(e)


def nuclear(z: int, mass: float, zt: int, mt: float) -> Nuclear:
    if not all(isfinite(x) and x > 0 for x in (z, mass, zt, mt)):
        raise ValueError("Positive nuclear stopping parameters required.")
    s = (mass + mt) * (z**.23 + zt**.23)
    k = 32.53*mt*mass/(z*zt*s)
    if 10*k >= 30:
        raise ValueError("Reduced energy crosses the low-energy nuclear branch.")
    return Nuclear(k, 846.21*z*zt*mass*6.022140857/(2*s*mt))


def crossing(si: Electronic, limit: int) -> tuple[float, float, float]:
    """Monotone crossing endpoints in keV/A; 10 denotes no positive-measure path."""
    if limit == 0:
        return (0., 0., 0.)
    if limit < 0:
        raise ValueError("Negative LET threshold.")
    target = limit * 1000.
    # Do not let binary roundoff decide an endpoint equality. None in this bundle.
    if isclose(target, si(10.), rel_tol=MARGIN):
        raise ValueError("Threshold indistinguishable from the table boundary.")
    if target > si(10.):
        return (10., 10., 10.)
    if si(TAIL) >= target:
        raise ValueError("Threshold in the analytic tail; not covered by this solver.")
    lo, hi = TAIL, 10.
    for _ in range(60):
        mid = (lo + hi)/2
        if si(mid) < target:
            lo = mid
        else:
            hi = mid
    # Allow for binary64, and verify that the widened bracket encloses the root.
    a, b = lo*(1-MARGIN), hi*(1+MARGIN)
    if not TAIL < a < b < 10 or not si(a) < target < si(b):
        raise ValueError("LET crossing not resolved.")
    return a, (lo+hi)/2, b


def paths(mass: float, al: Electronic, si: Electronic, n: Nuclear,
          ppd: int) -> tuple[float, dict[str, dict[str, float]]]:
    """Accumulate absolute paths backwards; no difference of near-equal total ranges."""
    if type(ppd) is not int or ppd < 8 or not isfinite(mass) or mass <= 0:
        raise ValueError("Positive source mass and valid grid density required.")
    crossings = {str(t): crossing(si, t) for t in THRESHOLDS}
    cuts = {v for triple in crossings.values() for v in triple if v > 0}
    grid = sorted({10**(-14+i/ppd) for i in range(1, 15*ppd)} | cuts | {TAIL, 10.}, reverse=True)
    sums = (0., 0., 0.)
    bounds = {10.: sums}
    b = 10.
    eb, (nb, db) = al(b), n.parts(b)
    scale = mass*.001  # dT_whole[MeV] = A*0.001 du
    for a in grid[1:]:
        ea, (na, da) = al(a), n.parts(a)
        width = scale*(b-a)
        # S_e increases; n(u)=N(u)/D(u) with N,D positive and increasing.
        # Upper stopping = eb+Nb/Da, lower stopping = ea+Na/Db.
        lower = width/(eb + nb/da)
        upper = width/(ea + na/db)
        estimate = .5*width*(1/(ea+na/da) + 1/(eb+nb/db))
        sums = sums[0]+lower, sums[1]+estimate, sums[2]+upper
        if a in cuts:
            bounds[a] = sums
        b, eb, nb, db = a, ea, na, da
    # At u<=1 the material multiplier freezes; ignoring nuclear stopping gives
    # analytic upper head integral. Its midpoint is used only for the tiny tail.
    k = al(1.)
    full_electronic_upper = scale*10**(1-al.p)/((1-al.p)*k)
    tail_upper = scale*TAIL**(1-al.p)/((1-al.p)*k)
    bounds[0.] = sums[0], sums[1]+tail_upper/2, sums[2]+tail_upper
    out = {}
    for key, (a, m, b) in crossings.items():
        lo = bounds[b][0]*(1-MARGIN)
        numerical_hi = bounds[a][2]*(1+MARGIN)
        hi = min(full_electronic_upper*(1+MARGIN), numerical_hi)
        if not 0 <= lo <= bounds[m][1] <= numerical_hi or not lo <= hi or not isfinite(hi):
            raise ValueError("Path enclosure failed.")
        # A raw trapezoid can exceed an independently known analytic cap (e.g.
        # exactly zero nuclear stopping). In that case report the cap, not an
        # estimate outside the proven interval. No such clipping in native data.
        value = min(bounds[m][1], hi)
        out[key] = {"lower_g_cm2": lo, "estimate_g_cm2": value, "upper_g_cm2": hi}
    return float(full_electronic_upper)*(1+MARGIN), out


def run(bundle: Path) -> dict[str, Any]:
    if native.sha256(bundle) != he.BUNDLE_SHA:
        raise ValueError("Requires the pinned 100/decade bundle.")
    for name, digest in he.EXTRA_PINS.items():
        if native.sha256(native.SOURCE / name) != digest:
            raise ValueError("Source pin mismatch.")
    raw = json.loads(bundle.read_bytes())
    floor = {(r["z"], r["material_z"]): r for r in raw["rows"] if r["energy_mev_per_nucleon"] == .01}
    if len(floor) != 168 or set(z for z, _ in floor) != EXPECTED_Z:
        raise ValueError("Incomplete floor roster.")
    backend = native.load_backend()
    cfg = native.configuration(backend)
    if cfg.get() != raw["backend_configuration"] or cfg.get()["low_energy"] != 0:
        raise ValueError("Incorrect CATIMA configuration.")
    mats = {t: backend.get_material(t) for t in VF}
    rows = []
    replay, refine, relative_width = 0., 0., 0.
    samples = (1e-12, 1e-7, .001, .1, .99, 1., 1.01, 3., 7., 10.)
    for z in sorted(EXPECTED_Z):
        mass = floor[z, 13]["mass_parameter_u"]
        if floor[z, 14]["mass_parameter_u"] != mass:
            raise ValueError("Al/Si source mass mismatch.")
        e, n = {}, {}
        p = backend.Projectile(mass, z, z)
        for t in VF:
            e[t] = electronic(z, t, floor[z, t]["stopping_electronic_mev_cm2_g"])
            n[t] = nuclear(z, mass, t, mats[t].get_element(0).A)
            for u in samples:
                p.T(.001*u)
                se = float(backend.sezi_dedx_e(p, mats[t], cfg))
                st = float(backend.dedx(p, mats[t], cfg))
                num, den = n[t].parts(u)
                replay = max(replay, abs(e[t](u)/se-1), abs((e[t](u)+num/den)/st-1))
        simple, fine = paths(mass, e[13], e[14], n[13], 512)
        _, coarse = paths(mass, e[13], e[14], n[13], 256)
        for key, v in fine.items():
            if v["estimate_g_cm2"]:
                refine = max(refine, abs(coarse[key]["estimate_g_cm2"]/v["estimate_g_cm2"]-1))
                relative_width = max(relative_width, (v["upper_g_cm2"]-v["lower_g_cm2"])/v["estimate_g_cm2"])
            elif any(coarse[key].values()):
                raise ValueError("Changed zero path under refinement.")
        rows.append({"z": z, "mass_parameter_u": mass, "al_range_upper_g_cm2": simple,
                     "si_let_upper_mev_cm2_mg": e[14](10.)/1000*(1+MARGIN),
                     "paths_by_let_threshold": fine})
    if replay > 2e-12 or refine >= .001 or relative_width >= .01:
        raise ValueError(f"Native replay or enclosure control failed: {replay}, {refine}, {relative_width}")
    return {"schema": "radar.catima.all.subfloor_models.v1", "bundle_sha256": he.BUNDLE_SHA,
            "source_package_pins": {**native.PINS, **he.EXTRA_PINS}, "configuration": cfg.get(),
            "relative_velocity_ceiling": {str(t): max_relative_velocity(t) for t in VF},
            "positive_energy_continuation": True, "table_floor_mev_per_source_a": .01,
            "native_range_origin_mev_per_source_a": .001, "numerical_relative_allowance": MARGIN,
            "native_samples_kev_per_source_a": samples, "native_comparisons": len(rows)*4*len(samples),
            "max_native_replay_relative_error": replay, "path_points_per_decade": [256, 512],
            "max_quadrature_refinement_relative_difference": refine,
            "max_path_enclosure_width_relative_to_estimate": relative_width,
            "status": "INCOMPLETE", "normative_export_allowed": False,
            "absolute_physical_range_bound_verified": False, "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=he.BUNDLE)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    data = json.dumps(run(args.bundle), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(data)


if __name__ == "__main__":
    main()
