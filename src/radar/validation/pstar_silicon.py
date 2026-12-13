"""Non-default, finite-domain proton/Si reference derived from NIST STAR 1.2.

The derivative text retains the original native energy, electronic and nuclear
stopping tokens for Si only. No Fortran or executable is redistributed. This
is NOT a rerun of NIST's spline, current web PSTAR, a claim of absolute
accuracy, or authorization to use these data for normative release.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import tarfile
from decimal import Context, Decimal, localcontext
from importlib.resources import files
from pathlib import Path

from radar.shielding.proton_si_let import ProtonSiLetTable

PSTAR_ARCHIVE_URL = "https://physics.nist.gov/PhysRefData/Star/STAR.tar.gz"
PSTAR_ARCHIVE_SHA256 = "b8241beb0e721b6b89dd316e32b23ac6c80e9a8908bd43da1570216de51de2c6"
PSTAR_SILICON_SHA256 = "2568b7db9180ace33eaa06c4a62e5b29ac294b5b38e100f1fe4007bd6d472573"
_ONLINE_DEFAULT_SHA256 = "256262b8c90159d3250fca0808d6ad1b003ff7e944da58291556e9b05aacf836"
_ONLINE_EXTRA_SHA256 = "8906b61d41ab0024b5104f066839e615e634ebe8233997a9fb250a9f7ba6b7fc"
_HEADER = (
    "# Derived and reformatted from NIST STAR 1.2 / PSTAR native data, material 014 SILICON.\n"
    "# Source: https://physics.nist.gov/PhysRefData/Star/STAR.tar.gz\n"
    "# Redistribution terms: https://physics.nist.gov/PhysRefData/Star/Text/download.html\n"
    "# Columns: proton kinetic energy [MeV], electronic stopping [MeV cm2/g], "
    "nuclear stopping [MeV cm2/g]\n"
)


def _data_statement(source: str, key: str) -> list[str]:
    # In fixed-format FORTRAN discard the label/continuation columns (including
    # continuation digits), not any of the numbers in the DATA statement.
    code = " ".join(line[6:72].strip() for line in source.splitlines() if line.startswith(" "))
    (match,) = re.findall(rf"\bDATA {key}/([^/]+)/", code)
    return [v.strip() for v in match.split(",")]


def pstar_knots(path: Path, material: str) -> tuple[list[str], ...]:
    """Unrounded E, electronic, nuclear, CSDA and detour columns for Al or Si."""
    if material not in ("13", "14"):
        raise ValueError("Only STAR 1.2 proton controls 13 (Al) and 14 (Si) are supported.")
    with path.open("rb") as stream:
        payload = stream.read(444_184)
    if hashlib.sha256(payload).hexdigest() != PSTAR_ARCHIVE_SHA256:
        raise ValueError("Unrecognized NIST STAR 1.2 archive SHA-256.")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:

        def member(name: str) -> str:
            handle = archive.extractfile(f"PSTAR/{name}")
            assert handle is not None  # Verified archive: all these are regular files.
            with handle:
                return handle.read().decode("ascii").strip().removesuffix("\x1a").strip()

        source, mats = member("PSTAR.f"), member("MATS").splitlines()
        display_ids = _data_statement(source, "IDNO")
        record_ids = _data_statement(source, "IND")
        if (
            len(mats) != 74
            or len(set(record_ids)) != 74
            or set(record_ids) != set(display_ids)
            or mats[display_ids.index("13")].strip() != "ALUMINUM"
            or mats[display_ids.index("14")].strip() != "SILICON"
        ):
            raise ValueError("PSTAR material registry mismatch.")
        n = 133
        energy = member("ENG.PRO").split()
        if (
            int(energy.pop(0)) != n
            or len(energy) != n
            or list(map(Decimal, energy)) != list(map(Decimal, _data_statement(source, "E")))
        ):
            raise ValueError("PSTAR energy grids disagree.")
        # PCONV READs 4 x NMAX columns (STE,STN,RG,DET) per record. PREAD
        # selects by IND; the displayed MATS order differs by the graphite entry.
        values = member("FPROT").split()
        if len(values) != 74 * 4 * n:
            raise ValueError("Unexpected FPROT record count.")
        offset = record_ids.index(material) * 4 * n
        columns = tuple(values[i:i+n] for i in range(offset, offset + 4*n, n))
    return (energy, *columns)


def reference_bytes_from_archive(path: Path) -> bytes:
    """Rebuild the redistributable reference from the one authenticated archive."""
    energy, electronic, nuclear, _, _ = pstar_knots(path, "14")
    return (
        _HEADER
        + "".join(f"{e} {s} {v}\n" for e, s, v in zip(energy, electronic, nuclear, strict=True))
    ).encode("ascii")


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
    reference = files("radar.validation").joinpath("reference", "pstar_silicon_1_2.txt")
    return _load(reference.read_bytes())


def pstar_silicon_from_archive(path: Path) -> ProtonSiLetTable:
    """Read the native knots from the source archive, checking both identities."""
    return _load(reference_bytes_from_archive(path))


def verify_online_controls(archive: Path, default_html: Path, extra_html: Path) -> int:
    """Replay the two retained official, four-significant-digit online controls.

    Compare exactly at source energies: no tolerances other than half of the
    printed last digit. The default web grid omits the native 22.5 MeV node.
    """
    with localcontext(Context(prec=32)):
        return _verify_online_controls(archive, default_html, extra_html)


def _verify_online_controls(archive: Path, default_html: Path, extra_html: Path) -> int:
    raw = reference_bytes_from_archive(archive)
    if hashlib.sha256(raw).hexdigest() != PSTAR_SILICON_SHA256:
        raise ValueError("Rebuilt silicon table differs from the pinned derivative.")
    rows = {
        e: (electronic, nuclear, electronic + nuclear)
        for line in raw.decode("ascii").removeprefix(_HEADER).splitlines()
        for e, electronic, nuclear in [tuple(map(Decimal, line.split()))]
    }
    checked: set[Decimal] = set()
    for path, digest, count in (
        (default_html, _ONLINE_DEFAULT_SHA256, 132),
        (extra_html, _ONLINE_EXTRA_SHA256, 1),
    ):
        with path.open("rb") as stream:
            data = stream.read(20_001)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unrecognized official online PSTAR response.")
        page = data.decode("ascii")
        if "PROTON STOPPING POWER AND RANGE" not in page or "SILICON" not in page:
            raise ValueError("Wrong particle or target in PSTAR response.")
        pre = page.split("<pre>", 1)[1].split("</pre>", 1)[0]
        found = 0
        for record in re.split(r"<br\s*/?>", pre):
            if not re.match(r"^\s*\d\.\d{3}E[+-]\d{2}\s", record):
                continue
            e, *values = map(Decimal, record.split())
            if e not in rows or e in checked or len(values) != 6:
                raise ValueError("Unexpected or duplicate online energy/columns.")
            for native, printed in zip(rows[e], values[:3], strict=True):
                exponent = printed.as_tuple().exponent
                if not isinstance(exponent, int):
                    raise ValueError("Non-finite online stopping value.")
                unit = Decimal(1).scaleb(exponent)
                if abs(native - printed) > unit / 2:
                    raise ValueError(
                        f"Native stopping differs beyond printed precision at {e} MeV."
                    )
            checked.add(e)
            found += 1
        if found != count:
            raise ValueError("Wrong number of online controls.")
    if checked != set(rows):
        raise ValueError("Not every native node has an online control.")
    return len(checked)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Replay offline native/online PSTAR silicon controls."
    )
    cli.add_argument("archive", type=Path)
    cli.add_argument("default_html", type=Path)
    cli.add_argument("extra_22_5_html", type=Path)
    args = cli.parse_args()
    if pstar_silicon_from_archive(args.archive) != load_pstar_silicon():
        raise ValueError("Installed and rebuilt PSTAR silicon references differ.")
    n = verify_online_controls(args.archive, args.default_html, args.extra_22_5_html)
    print(f"Verified {n} native Si nodes x 3 stopping columns against retained online controls.")
