"""Verify the four bundled RADBELT maps against one pinned, local PyPI wheel."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from radar.data.integrity import validate_normative_resource_integrity

# https://pypi.org/pypi/radbelt/0.1.8/json (cp312-cp312-win_amd64)
WHEEL_SHA256 = "1206e248606cc68b53a5052d9d2c1609d7d0d4736b2a1a38bfa681f571259ccb"
WHEEL_BYTES = 465_888
MAPS = ("ae8min.asc", "ae8max.asc", "ap8min.asc", "ap8max.asc")


def verify(wheel: Path) -> dict[str, str]:
    """Read data only. Do not install, execute or extract the external package."""
    with wheel.open("rb") as stream:
        raw = stream.read(WHEEL_BYTES + 1)
    if len(raw) != WHEEL_BYTES or sha256(raw).hexdigest() != WHEEL_SHA256:
        raise ValueError("Expected the pinned radbelt-0.1.8-cp312-cp312-win_amd64.whl")
    verified = {}
    with ZipFile(BytesIO(raw)) as archive:
        for name in MAPS:
            entry = validate_normative_resource_integrity(f"erb/{name}")
            data = archive.read(f"radbelt/extern/aep8/{name}").replace(b"\r\n", b"\n")
            if len(data) != entry.byte_count or sha256(data).hexdigest() != entry.sha256:
                raise ValueError(f"{name} differs from the upstream map after CRLF to LF.")
            verified[name] = entry.sha256
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    for filename, digest in verify(parser.parse_args().wheel).items():
        print(filename, digest)
