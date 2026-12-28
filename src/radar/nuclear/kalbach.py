"""Conditional CM emission law for TENDL p + Al-27 -> p + X.

ENDF-6 MF6 LAW=1 LANG=2; Kalbach (1988), doi:10.1103/PhysRevC.37.2350.
The slope convention here follows NJOY2016 acecm/bachaa for 1001,1001,13027.
This is not yet a laboratory-frame response or a transport operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cbrt, exp, expm1, hypot, isfinite, sqrt

from radar.nuclear.tendl import TendlMf6ProtonPdfPoint


def _binding(a: int, z: int) -> float:
    """Liquid-drop term in MeV for the Kalbach systematics, not a mass table."""
    asymmetry = (a - 2 * z) ** 2 / a
    radius = cbrt(a)
    return (
        15.68 * a
        - 28.07 * asymmetry
        - 18.56 * radius * radius
        + (33.22 * asymmetry - 0.717 * z * z) / radius
        + 1.211 * z * z / a
    )


# Both incoming and emitted particles are protons. The compound is Si-28;
# removing that proton for the slope calculation gives Al-27 in both cases.
_SEPARATION_MEV = _binding(28, 14) - _binding(27, 13)
# AWI and AWR in neutron mass units from the retained ENDF MF1/451.
PROTON_AL27_DRIFT = 0.9991673 / (26.74975 + 0.9991673)


def proton_al27_slope(incident_lab_mev: float, emitted_cm_mev: float) -> float:
    """Dimensionless slope when the evaluated LIST supplies r only."""
    if not (0 < incident_lab_mev <= 200 and 0 <= emitted_cm_mev <= 200):
        raise ValueError("Expected p+Al-27 energies within TENDL support in MeV.")
    ea = incident_lab_mev * (27 / 28) + _SEPARATION_MEV
    eb = emitted_cm_mev * (28 / 27) + _SEPARATION_MEV
    x1 = min(130.0, ea) * eb / ea
    x3 = min(41.0, ea) * eb / ea
    return 0.04 * x1 + 1.8e-6 * x1**3 + 6.7e-7 * x3**4


@dataclass(frozen=True)
class KalbachMann:
    precompound_fraction: float
    slope: float

    def __post_init__(self) -> None:
        if not (0 <= self.precompound_fraction <= 1 and isfinite(self.slope) and self.slope >= 0):
            raise ValueError("Invalid Kalbach-Mann parameters.")

    @classmethod
    def from_proton_al27(cls, point: TendlMf6ProtonPdfPoint) -> KalbachMann:
        """Decode one continuous CM proton knot; never infer isotropy from missing data."""
        if point.reference_frame_lct not in (2, 3) or point.angular_lang != 2 or point.discrete:
            raise ValueError("Expected continuous CM proton data with LANG=2.")
        params = point.angular_parameters
        if len(params) == 2:
            return cls(params[0], params[1])
        if len(params) == 1:
            return cls(
                params[0], proton_al27_slope(point.incident_energy_mev, point.emitted_energy_mev)
            )
        raise ValueError("Kalbach-Mann proton data require NA=1 or 2.")

    def density(self, mu_cm: float) -> float:
        """Probability per cosine, azimuth integrated. The energy PDF is separate."""
        if not -1 <= mu_cm <= 1:
            raise ValueError("CM cosine must be in [-1, 1].")
        a = self.slope
        if a == 0:
            return 0.5
        r = self.precompound_fraction
        # a[cosh(a mu) + r sinh(a mu)] / (2 sinh a), without overflow.
        forward = (1 + r) * exp(a * (mu_cm - 1))
        backward = (1 - r) * exp(-a * (mu_cm + 1))
        return 0.5 * (forward + backward) * (a / -expm1(-2 * a))


def proton_al27_lab_classical(
    incident_lab_mev: float, emitted_cm_mev: float, mu_cm: float
) -> tuple[float, float | None]:
    """Nonrelativistic reference for the same projectile and ejectile mass.

    Return energy and the cosine relative to the incident proton. At rest
    there is no direction. Fold weights in CM; do not reuse the CM PDF as
    a density per laboratory cosine.
    """
    if not (0 < incident_lab_mev <= 200 and 0 <= emitted_cm_mev <= 200 and -1 <= mu_cm <= 1):
        raise ValueError("Invalid TENDL p+Al-27 energies or CM cosine.")
    drift = sqrt(incident_lab_mev) * PROTON_AL27_DRIFT
    longitudinal = drift + sqrt(emitted_cm_mev) * mu_cm
    transverse = sqrt(emitted_cm_mev * (1 - mu_cm) * (1 + mu_cm))
    speed = hypot(longitudinal, transverse)
    if not speed:
        return 0.0, None
    return speed * speed, longitudinal / speed
