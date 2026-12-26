"""Offline PSTAR silicon reference for diagnostics, not the CATIMA transport table."""

import hashlib
from decimal import Context, Decimal, localcontext
from importlib.resources import files

from radar.shielding.proton_si_let import ProtonSiLetTable

PSTAR_SILICON_SHA256 = "2568b7db9180ace33eaa06c4a62e5b29ac294b5b38e100f1fe4007bd6d472573"
_HEADER = (
    "# Derived and reformatted from NIST STAR 1.2 / PSTAR native data, material 014 SILICON.\n"
    "# Source: https://physics.nist.gov/PhysRefData/Star/STAR.tar.gz\n"
    "# Redistribution terms: https://physics.nist.gov/PhysRefData/Star/Text/download.html\n"
    "# Columns: proton kinetic energy [MeV], electronic stopping [MeV cm2/g], "
    "nuclear stopping [MeV cm2/g]\n"
)


def _load(raw: bytes) -> ProtonSiLetTable:
    if hashlib.sha256(raw).hexdigest() != PSTAR_SILICON_SHA256:
        raise ValueError("Unrecognized PSTAR silicon reference SHA-256.")
    data = raw.decode("ascii").removeprefix(_HEADER)
    rows = [tuple(map(Decimal, line.split())) for line in data.splitlines()]
    # Decimal arithmetic retains source decimal values through total formation
    # and conversion from cm²/g to cm²/mg, before the one rounding to binary64.
    with localcontext(Context(prec=32)):
        return ProtonSiLetTable(
            energy_mev=tuple(float(e) for e, _, _ in rows),
            let_electronic_mev_cm2_mg=tuple(float(s / 1000) for _, s, _ in rows),
            let_nuclear_mev_cm2_mg=tuple(float(v / 1000) for _, _, v in rows),
            let_total_mev_cm2_mg=tuple(float((s + v) / 1000) for _, s, v in rows),
        )


def load_pstar_silicon() -> ProtonSiLetTable:
    """Load 133 authenticated native knots, 0.001..10 000 MeV, without network I/O."""
    reference = files("radar.data").joinpath("pstar_silicon_1_2.txt")
    return _load(reference.read_bytes())
