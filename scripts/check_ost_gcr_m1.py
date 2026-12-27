"""Independent Appendix V check for the OST v8 external GCR spectrum (step 4.8 M1).

Run with python -m scripts.check_ost_gcr_m1. The reference does not call
production formula, units, parameter-table or solar-calendar helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, floor, fsum, isfinite, log, log1p, pi, sqrt
from typing import NamedTuple

from radar.core.project import MissionConfig
from radar.core.types import AngularBasis, AssessmentMode, SolarActivityLevel, SpectrumQuantity
from radar.core.units import Unit
from radar.gcr.model import (
    GcrModelInput,
    OstGcrModel,
    ost_gcr_delay_months_for_timeline_energy,
)
from radar.gcr.parameters import (
    OST_NEK_HE_BC_PRINTED,
    OST_NEK_HE_BC_USED,
    get_ost_akl_parameters,
    get_ost_gcr_ion_parameters,
    get_ost_nek_parameters,
)
from radar.solar_activity.model import build_mission_solar_activity
from radar.solar_activity.ost import ost_wolf_number_cycle_table

# Independent reading of the supplied OST, change 2, printed pp. 104-106.
# Z is the row number starting at 1. Symbol A C gamma alpha. For Z>28
# the exponents are 2.63 3.01 unless C=0, in which case both cells are blank.
_V1 = """H 1 13200 2.93 2.85
He 4 1720 2.64 3.12
Li 6.9 12 2.91 3.41
Be 9 6.3 2.64 4.30
B 10.8 32 2.90 3.93
C 12 63.4 2.64 3.18
N 14 31 2.90 3.77
O 16 55 2.64 3.11
F 19 1.4 2.88 4.05
Ne 20.2 7.7 2.64 3.11
Na 23 2.5 2.86 3.14
Mg 24.3 11.3 2.64 3.65
Al 27 3.1 2.85 3.46
Si 28.1 9.5 2.64 3.00
P 31 1.1 2.84 4.04
S 32.1 2.5 2.64 3.30
Cl 35.4 .98 2.83 4.40
Ar 39.9 1.6 2.64 4.33
K 39.1 .90 2.82 4.49
Ca 40.1 1.39 2.64 2.93
Sc 44.9 .70 2.80 3.78
Ti 47.9 1.8 2.64 3.79
V 50.9 .95 2.79 3.50
Cr 52 1.41 2.64 3.28
Mn 54.9 .98 2.78 3.29
Fe 55.8 8.4 2.64 3.01
Co 58.9 .07 2.77 4.25
Ni 58.7 .4 2.64 3.52
Cu 63.5 6.34e-3
Zn 65.4 8.2e-3
Ga 69.7 6.06e-4
Ge 72.6 1.30e-3
As 74.9 8.30e-5
Se 79 4.85e-4
Br 79.9 9.04e-5
Kr 83.8 2.52e-4
Rb 85.5 8.20e-5
Sr 87.6 2.70e-4
Y 88.9 6.05e-5
Zr 91.2 1.50e-4
Nb 92.9 2.70e-5
Mo 95.9 7.54e-5
Tc 97 8.80e-6
Ru 101 2.88e-5
Rh 102.9 1.49e-5
Pd 106.4 4.28e-5
Ag 107.9 1.39e-5
Cd 112.4 3.72e-5
In 114.8 8.20e-6
Sn 118.7 4.38e-5
Sb 121.8 9.20e-6
Te 127.6 5.31e-5
I 126.9 1.02e-5
Xe 131.3 2.51e-5
Cs 132.9 6.00e-6
Ba 137.3 6.24e-5
La 138.9 5.50e-6
Ce 140.1 1.67e-5
Pr 140.9 4.00e-6
Nd 144.2 1.49e-5
Pm 144.2 1.70e-6
Sm 145 1.67e-5
Eu 150.4 2.80e-6
Gd 152 1.30e-5
Tb 157.3 3.20e-6
Dy 158.9 1.30e-5
Ho 162.5 4.90e-6
Er 164.9 8.20e-6
Tm 167.3 1.60e-6
Yb 168.9 8.20e-6
Lu 173 1.20e-6
Hf 175 7.50e-6
Ta 178.5 1.66e-5
W 180.9 7.50e-6
Re 183.9 2.60e-6
Os 186.2 1.11e-5
Ir 190.2 7.30e-6
Pt 192.2 1.39e-5
Au 195.1 2.60e-6
Hg 197 4.50e-6
Tl 200.6 1.30e-6
Pb 200.4 1.30e-5
Bi 207.2 6.80e-7
Po 209 0
At 210 0
Rn 222 0
Fr 223 0
Ra 226 0
Ac 227 0
Th 232 7.50e-7
Pa 231 0
U 238 4.57e-7"""

# V.3, p. 107, and G.1, p. 109. The repeated 12th row starts a new cycle.
AKL = {2: 1.2e-3, 6: 4.6e-6, 7: 4.6e-5, 8: 2.4e-4, 10: 2.4e-5, 18: 4.6e-7}
CYCLES = {
    SolarActivityLevel.MINIMUM: (2.6, 15, 25.6, 49.3, 67.4, 70.3, 61.3, 42.7, 25.6, 13.3, 7.4),
    SolarActivityLevel.MEAN: (7.1, 19.4, 63.2, 98.4, 107.4, 104.9, 82, 55.1, 34.5, 21.3, 11.7),
    SolarActivityLevel.MAXIMUM: (
        11.5,
        33.9,
        100.8,
        147.5,
        147.4,
        139.5,
        102.6,
        67.4,
        43.4,
        29.4,
        16,
    ),
}
GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 10000.0, 100000.0)
VERSION = "ost_134_1044_2007_change_2_appendix_v_v8"


class Ion(NamedTuple):
    symbol: str
    z: int
    a: float
    c: float
    gamma: float
    alpha: float


def _ions() -> tuple[Ion, ...]:
    rows = []
    for z, line in enumerate(_V1.splitlines(), 1):
        symbol, a, c, *powers = line.split()
        gamma, alpha = map(float, powers) if powers else (2.63, 3.01)
        rows.append(Ion(symbol, z, float(a), float(c), gamma, alpha))
    return tuple(rows)


IONS = _ions()


def printed_nek_coefficients(z: int) -> tuple[float, float, float, float]:
    """Table V.2, p. 107, including the printed He exponent."""
    if z == 1:
        return 0.041, 0.0257, 3.5, 0.0
    if z == 2:
        return 0.036, 0.066, 2.45, 0.0
    if 6 <= z <= 28:  # RADAR interpretation of Q in table V.2: Q = Z
        return (
            0.00023 * exp(-0.18 * z),
            0.0164 * exp(0.05 * z),
            2.47 + 0.17 * sqrt(z),
            0.016 - 0.03 * z ** (-0.5),
        )
    return 0.0, 0.0, 0.0, 0.0


def nek_coefficients(z: int) -> tuple[float, float, float, float]:
    """Engineering reference: change only the exponent of b_c(He)."""
    ac, bc, ag, bg = printed_nek_coefficients(z)
    return ac, 0.0066 if z == 2 else bc, ag, bg


def check_tables() -> None:
    if OST_NEK_HE_BC_PRINTED != printed_nek_coefficients(2)[1]:
        raise ValueError("V.2: printed b_c(He)")
    if OST_NEK_HE_BC_USED != nek_coefficients(2)[1]:
        raise ValueError("V.2: engineering b_c(He)")
    main = get_ost_gcr_ion_parameters()
    nek = get_ost_nek_parameters()
    akl = get_ost_akl_parameters()
    if (
        len(IONS) != 92
        or set(main) != {p.symbol for p in IONS}
        or set(nek) != set(range(1, 29))
        or {x.z for x in akl.values()} != AKL.keys()
        or len(akl) != 6
    ):
        raise ValueError("Wrong species roster")
    for p in IONS:
        q = main[p.symbol]
        if (q.symbol, q.z, q.mass_number, q.c) != p[:4] or p.c and (q.gamma, q.alpha) != p[4:]:
            raise ValueError(f"V.1: {p.symbol}")
        if p.z <= 28:
            k = nek[p.z]
            if k.z != p.z or any(
                abs(a - b) > 2e-15 * abs(b)
                for a, b in zip(
                    (k.ac, k.bc, k.ag, k.bg),
                    nek_coefficients(p.z),
                    strict=True,
                )
            ):
                raise ValueError(f"V.2: {p.symbol}")
        if p.z in AKL:
            v = akl[p.symbol]
            if (v.symbol, v.z, v.c) != (p.symbol, p.z, AKL[p.z]):
                raise ValueError(f"V.3: {p.symbol}")


class Sample(NamedTuple):
    delay: float
    lagged_w: float
    main: float
    nek: float
    akl: float

    @property
    def total(self) -> float:
        return fsum((self.main, self.nek, self.akl))


def reference(
    p: Ion, energy: float, month: int, n: int, level: SolarActivityLevel, mass: float = 938.0
) -> Sample:
    """Independent log-domain spectrum with a rigidity Jacobian, E in MeV/u."""
    cycle = CYCLES[level]
    w, lo, hi = cycle[month // 12], min(cycle), max(cycle)
    w16 = cycle[((month - 16) // 12) % 11]
    momentum = sqrt(energy * (2 * mass + energy))
    beta = momentum / (mass + energy)
    r = momentum * p.a / (1000 * p.z)
    tau = (-1) ** n * ((w16 - lo) / hi) ** 0.2
    delay = ((1 + tau) * 16.5 / r**0.1 + (1 - tau) * 7.5 / r**0.45) / 2
    wl = cycle[floor((month + 0.5 - delay) / 12) % 11]
    polarity = 1 if month // 12 >= cycle.index(hi) else -1
    drift = (-1) ** (n - 1) * polarity * (1 - ((w - lo) / (hi - lo)) ** 2.7)
    r0 = 0.28 * wl**0.09 + 0.0004 * wl**1.45
    u = beta * r / r0
    delta = 5.5 + 1.13 * drift * u * exp(-u)
    dr_de = (mass + energy) * p.a / (1000 * p.z * momentum)
    density = (
        0.0
        if not p.c
        else exp(log(p.c) + p.alpha * log(beta) - p.gamma * log(r) - delta * log1p(r0 / r**1.15))
    )
    main = (density / 10000) * dr_de
    ac, bc, ag, bg = nek_coefficients(p.z)
    nek = 0.0 if not ac else exp(log(ac) - ag * log(energy) + w * (bc + bg * log(energy)))
    # RADAR engineering extension, not a prescription in V.13: number of
    # months from the nearest model minimum to the sampled midpoint.
    t = (min(month, 131 - month) + 0.5) / 12
    slope = 0.15 - 0.000045 * t**4.6
    if slope <= 0:
        raise ValueError(f"Nonpositive folded AKL slope at month {month}")
    # V.13 / table V.3 omit sr^-1. Interpret AKL as already omnidirectional
    # per MeV/u on the source grid; 30 MeV/u is not a truncation point.
    akl = AKL.get(p.z, 0.0) * exp(-0.08 * t**2.5 - slope * energy)
    # Only V.1 starts per sr. V.10 and V.13 are already omnidirectional.
    return Sample(delay, wl, 4 * pi * main, nek, akl)


@dataclass
class Stats:
    positive: int = 0
    zeros: int = 0
    maximum: float = 0.0

    def add(self, actual: float, expected: float, case: tuple[object, ...]) -> None:
        if actual == expected == 0.0:
            self.zeros += 1
            return
        if not (isfinite(actual) and isfinite(expected) and min(actual, expected) > 0):
            raise ValueError(f"{case}: invalid or unpaired zero {actual} vs {expected}")
        err = abs(actual - expected) / expected
        if err > 3e-13:
            raise ValueError(f"{case}: {actual} vs {expected}, error={err}")
        self.maximum = max(self.maximum, err)
        self.positive += 1


def check_cycle(n: int, level: SolarActivityLevel, stats: dict[str, Stats]) -> None:
    mission = MissionConfig(
        launch_year=2020 + 11 * (n - 25), lifetime_years=11, solar_activity_level=level
    )
    solar = build_mission_solar_activity(
        mission, ost_wolf_number_cycle_table(level), 2020, reference_cycle_number=25
    )
    model = OstGcrModel(energy_grid_mev_per_nucleon=GRID, solar_activity=solar)
    if solar.cycle_table_wolf_numbers != CYCLES[level] or model.version != VERSION:
        raise ValueError("Unexpected cycle or model version")
    totals: dict[tuple[str, float], list[float]] = {(p.symbol, e): [] for p in IONS for e in GRID}
    for m in range(132):
        spectra = model._source_spectra_for_month(solar, m)
        for p, ion in zip(IONS, spectra.ions, strict=True):
            if ion.symbol != p.symbol:
                raise ValueError("Unexpected species order")
            flux = Unit.DIFFERENTIAL_FLUX if p.z == 1 else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
            for spectrum in (ion.main, ion.nek, ion.akl, ion.total):
                if (
                    spectrum.x != GRID
                    or spectrum.y_unit is not flux
                    or spectrum.x_unit is not (Unit.MEV if p.z == 1 else Unit.MEV_PER_NUCLEON)
                    or spectrum.angular_basis is not AngularBasis.OMNIDIRECTIONAL_4PI
                ):
                    raise ValueError(f"Incorrect units or grid for {p.symbol}")
            for j, e in enumerate(GRID):
                ref = reference(p, e, m, n, level)
                case = (n, level, m, p.symbol, e)
                dt = ost_gcr_delay_months_for_timeline_energy(
                    solar_activity=solar,
                    mission_month_index=m,
                    energy_mev_per_nucleon=e,
                    mass_to_charge=p.a / p.z,
                )
                stats["delay"].add(dt, ref.delay, case)
                if solar.wolf_number_at_mission_month_coordinate(m + 0.5 - dt) != ref.lagged_w:
                    raise ValueError(f"Incorrect lagged W: {case}")
                for key in ("main", "nek", "akl", "total"):
                    stats[key].add(getattr(ion, key).y[j], getattr(ref, key), (*case, key))
                totals[p.symbol, e].append(ref.total)

    result = model.calculate(GcrModelInput(mission, solar))
    seen = set()
    for s in result.spectra:
        if s.quantity not in (
            SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
            SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        ):
            continue
        if (
            s.species is None
            or s.x != GRID
            or s.angular_basis is not AngularBasis.OMNIDIRECTIONAL_4PI
        ):
            raise ValueError("Missing or invalid mission spectrum")
        symbol = s.species.symbol
        peak = s.quantity is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
        if peak:
            unit = (
                Unit.DIFFERENTIAL_FLUX
                if symbol == "H"
                else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
            )
        else:
            unit = (
                Unit.DIFFERENTIAL_FLUENCE
                if symbol == "H"
                else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY
            )
        if (
            s.y_unit is not unit
            or (symbol, peak) in seen
            or s.assessment_mode is not (AssessmentMode.PEAK if peak else AssessmentMode.CUMULATIVE)
        ):
            raise ValueError(f"Wrong mission units, mode or duplicate: {symbol}")
        seen.add((symbol, peak))
        for e, value in zip(GRID, s.y, strict=True):
            monthly = totals[symbol, e]
            expected = max(monthly) if peak else fsum(monthly) * 31557600 / 12
            stats["peak" if peak else "fluence"].add(value, expected, (n, level, symbol, e, peak))
    if len(seen) != 2 * len(IONS):
        raise ValueError("Incomplete mission check")


def mass_sensitivity() -> None:
    """Compare old / printed (938) - 1 on shared nodes; validate production against 938."""
    from radar.shielding.mission_grids import mission_grids

    grid = mission_grids().gcr_base
    mission = MissionConfig(launch_year=2026, lifetime_years=5)
    solar = build_mission_solar_activity(
        mission,
        ost_wolf_number_cycle_table(SolarActivityLevel.MEAN),
        2020,
        reference_cycle_number=25,
    )
    current = OstGcrModel(energy_grid_mev_per_nucleon=grid, lag_boundary_grid=True)
    result = current.calculate(GcrModelInput(mission, solar))
    peak = SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
    fluence = SpectrumQuantity.DIFFERENTIAL_FLUENCE
    actual = {
        (s.species.symbol, s.quantity): dict(zip(s.x, s.y, strict=True))
        for s in result.spectra
        if s.species and s.quantity in (peak, fluence)
    }
    checked = Stats()
    changed = 0
    worst: dict[str, tuple[float, str, float, int | None]] = {}
    above: dict[str, int] = {}

    def record(label: str, a: float, b: float, ion: str, e: float, m: int | None) -> None:
        deviation = abs(a - b) / b  # relative to the printed mass
        if label not in worst or deviation > worst[label][0]:
            worst[label] = deviation, ion, e, m
        if deviation >= 0.01:
            above[label] = above.get(label, 0) + 1

    for p in IONS:
        for energy in grid:
            if not p.c:
                for kind in (peak, fluence):
                    checked.add(actual[p.symbol, kind][energy], 0.0, (p.symbol, energy, kind))
                continue
            baseline, printed = [], []
            for month in range(72, 132):  # Jan 2026 through Dec 2030
                x = reference(p, energy, month, 25, SolarActivityLevel.MEAN, mass=938.2720813)
                y = reference(p, energy, month, 25, SolarActivityLevel.MEAN)
                changed += int(x.lagged_w != y.lagged_w)
                record("monthly main", x.main, y.main, p.symbol, energy, month)
                record("monthly total", x.total, y.total, p.symbol, energy, month)
                baseline.append(x.total)
                printed.append(y.total)
            checked.add(actual[p.symbol, peak][energy], max(printed), (p.symbol, energy, peak))
            checked.add(
                actual[p.symbol, fluence][energy],
                fsum(printed) * 31557600 / 12,
                (p.symbol, energy, fluence),
            )
            if abs(fsum(baseline) / fsum(printed) - 1) >= 0.01:
                print(
                    "fluence >=1%",
                    p.symbol,
                    energy,
                    fsum(printed) * 2629800,
                    fsum(baseline) * 2629800,
                )
            record("peak", max(baseline), max(printed), p.symbol, energy, None)
            record("fluence", fsum(baseline), fsum(printed), p.symbol, energy, None)
    print("Different lagged W:", changed, "base energies:", len(grid))
    print("Production peak and fluence at shared energies:", checked)
    for label, maximum in worst.items():
        print(label, ">=1%:", above.get(label, 0), "worst vs 938:", maximum)


if __name__ == "__main__":
    check_tables()
    checks = {k: Stats() for k in ("delay", "main", "nek", "akl", "total", "peak", "fluence")}
    for cycle in (24, 25):
        for activity in CYCLES:
            check_cycle(cycle, activity, checks)
            print(cycle, activity, "ok", flush=True)
    for name, summary in checks.items():
        print(name, summary)
    mass_sensitivity()
