"""Exclusive finite JSON reports, optionally compressed without time/path headers."""
from __future__ import annotations

import gzip
import json
from pathlib import Path


def write_new_json_report(path: Path, report: object) -> None:
    """Preserve existing artifacts and validate serialization before creating one.

    A ``.gz`` suffix selects lossless deterministic gzip. The uncompressed
    payload is the same sorted UTF-8 JSON, including its final newline. No
    timestamp, destination filename or machine-specific path enters the header.
    """
    if path.exists():
        raise FileExistsError(path)
    payload = (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        if path.suffix.casefold() == ".gz":
            with gzip.GzipFile(filename="", mode="wb", fileobj=stream,
                               compresslevel=6, mtime=0) as compressed:
                compressed.write(payload)
        else:
            stream.write(payload)
