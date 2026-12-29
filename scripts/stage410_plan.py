"""Frozen design of step 4.10. Geometry IDs are not scenario counts."""

from dataclasses import asdict, dataclass
from itertools import product

from radar.core.constants import DEFAULT_SHIELD_THICKNESSES_G_CM2
from radar.core.profiles import MethodologyProfile
from radar.core.project import (
    CalculationConfig,
    MethodologyConfig,
    MissionConfig,
    OrbitConfig,
    ShieldingConfig,
    fast_irene_group,
)
from radar.core.types import AssessmentMode, DoseQuantity, OrbitType
from radar.core.units import Unit

DEPTHS = (0.01, 0.1, 1.0, 3.0, 10.0)
# The 4.10.2 transport checks reuse the incident spectra of the frozen queue.
AL_DEPTHS = DEFAULT_SHIELD_THICKNESSES_G_CM2
MODES = ("peak", "cumulative")
PROFILES = {
    "8": MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
    "9": MethodologyProfile.OST_WITH_IRENE_ERB,
}
# Perigee, apogee (km), inclination, argument of perigee (degrees).
# The first three are the pre-existing calibration set, not new validation orbits.
ORBITS = {
    "GEO": (35786, 35786, 0, 0),
    "LEO": (400, 400, 51.6, 0),
    "HEO": (500, 39700, 63.4, 0),
    "EQ350": (350, 350, 0, 0),
    "EQ600": (600, 600, 0, 0),
    "EQ1500": (1500, 1500, 0, 0),
    "IN550": (550, 550, 53, 0),
    "IN1200": (1200, 1200, 30, 0),
    "IN1999": (1999, 1999, 55, 0),
    "ME2000": (2000, 2000, 55, 0),
    "PO450": (450, 450, 90, 0),
    "SS600": (600, 600, 97.8, 0),
    "SS800": (800, 800, 98.6, 0),
    "PO1500": (1500, 1500, 90, 0),
    "ME8063": (8063, 8063, 0, 0),
    "ME19100": (19100, 19100, 64.8, 0),
    "ME20200": (20200, 20200, 55, 0),
    "GS5": (35786, 35786, 5, 0),
    "GS15": (35786, 35786, 15, 0),
    "HE90": (500, 39700, 63.4, 90),
    "HE270": (500, 39700, 63.4, 270),
    "GT6": (250, 35786, 6, 0),
    "GT28": (250, 35786, 28.5, 180),
    "EL12": (1000, 12000, 45, 90),
}


@dataclass(frozen=True)
class Case:
    orbit: str
    model: str
    mode: str
    control: str = ""
    year: int = 2026
    years: int = 5
    kp: int = 3
    q: float = 0.1
    depths: tuple[float, ...] = DEPTHS

    @property
    def key(self):
        return "_".join(filter(None, (self.orbit, self.model, self.mode, self.control)))

    def init_args(self):
        lo, hi, inc, arg = ORBITS[self.orbit]
        return [
            "--perigee-km",
            str(lo),
            "--apogee-km",
            str(hi),
            "--inclination-deg",
            str(inc),
            "--argument-of-perigee-deg",
            str(arg),
            "--launch-year",
            str(self.year),
            "--lifetime-years",
            str(self.years),
            "--kp",
            str(self.kp),
            "--sep-exceedance-probability",
            str(self.q),
            "--assessment-mode",
            self.mode,
            "--erb-model",
            f"AE{self.model}/AP{self.model}",
            *(x for d in self.depths for x in ("--shield-thickness", str(d))),
        ]

    def expected(self):
        """Construct the contract independently of the CLI defaults."""
        lo, hi, inc, arg = ORBITS[self.orbit]
        orbit = OrbitConfig(
            OrbitType.CIRCULAR if lo == hi else OrbitType.ELLIPTIC, lo, hi, inc, arg
        )
        fast = self.model == "9"
        peak = self.mode == "peak"
        return CalculationConfig(
            mission=MissionConfig(self.year, self.years, sep_exceedance_probability=self.q),
            orbit=orbit,
            shielding=ShieldingConfig(self.depths),
            kp=self.kp,
            methodology=MethodologyConfig(profile=PROFILES[self.model]),
            irene_fast=fast,
            irene_fast_group=fast_irene_group(orbit) if fast else 1,
            mission_grid_v3=True,
            assessment_mode=AssessmentMode(self.mode),
            dose_quantity=DoseQuantity.DOSE_RATE if peak else DoseQuantity.ACCUMULATED_DOSE,
            dose_unit=Unit.RAD_PER_SECOND if peak else Unit.RAD,
        )


BASE = tuple(Case(*row) for row in product(ORBITS, PROFILES, MODES))
EXTRA = (
    Case("LEO", "8", "peak", "kp0", kp=0),
    Case("LEO", "8", "peak", "kp9", kp=9),
    Case("GEO", "9", "peak", "q05", q=0.05),
    Case("GEO", "9", "peak", "q25", q=0.25),
    Case("HEO", "8", "cumulative", "year2027", year=2027),
    Case("GEO", "9", "cumulative", "one_year", years=1),
    Case("GEO", "9", "cumulative", "cycle", year=2030, years=2),
    Case("HEO", "8", "cumulative", "thickness", depths=(0.3, 0.5, 1.5, 2.0)),
)
CASES = {case.key: case for case in BASE + EXTRA}
CALIBRATION = ("GEO", "LEO", "HEO")
# Dense comparisons share both modes in a single call. Do the shortest new
# traces first, not the most expensive polar ones. Never infer L from height.
REFERENCES = CALIBRATION + tuple(
    sorted(
        (name for name in ORBITS if name not in CALIBRATION),
        key=lambda name: -sum(ORBITS[name][:2]),
    )
)


def plan():
    if len(set(ORBITS.values())) != 24 or len(BASE) != 96 or len(CASES) != len(BASE) + len(EXTRA):
        raise ValueError("Duplicate geometry or project ID.")
    return {
        "orbits": ORBITS,
        "cases": {k: asdict(c) for k, c in CASES.items()},
        "order": (
            list(CASES)
            + [f"{name}_dense" for name in CALIBRATION]
            + [f"{name}_maps" for name in ORBITS]
            + [f"{name}_dense" for name in REFERENCES if name not in CALIBRATION]
        ),
        "calibration": CALIBRATION,
        "base_count": len(BASE),
        "fast_limit_percent": 10,
        "dense_scale": 2,
        "normative_export_allowed": False,
    }
