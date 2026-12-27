"""Pack signed Step 4.3 midpoint reductions, never assembled spectra or probes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path

import numpy as np

from radar.erb import irene as model
from radar.report_io import write_new_json_report
from scripts import check_irene_full as full
from scripts.irene_peak_rows import winners
from scripts.stage45_erb_inputs import AP9_INDEX, ORBITS, OUTPUTS, _read


def _case(folder: Path, name: str, signature: str) -> full.Record:
    run = _read(folder / f"irene_43_{name}_2_v3.json", signature, canonical=True)
    config, _, seconds = full._setup(name)
    if (run["orbit"] != asdict(config.orbit) or run["mission"] != asdict(config.mission)
            or run["scale"] != 2 or run["model"] != model.IreneMissionErbModel.version):
        raise ValueError(f"{name}: incompatible Step 4.3 run.")
    archive = folder / "irene_full_20261226"
    selected = winners(archive, name, 2)
    accs = {s: model._MissionIntegral(*grids) for s, grids in full.SPECIES.items()}
    blocks = []
    for i, path in enumerate(sorted((archive / f"{name}-2").glob("*.json"))):
        key = json.loads(path.read_bytes())["key"]
        if (key["index"], key["schema"], key["grids"], key["version"], key["scale"], key["orbit"]) != (
            i, full.SCHEMA, full._signature(full.SPECIES), full.MIDPOINT_VERSION, 2, name
        ):
            raise ValueError(f"{path}: inconsistent midpoint block identity.")
        block = full._load(path, key)
        peaks = {}
        for species, acc in accs.items():
            full._merge(acc, block[species], key)
            if species in selected.get(i, {}):
                indices = full._load(
                    folder / "irene_43_rows" / f"{name}-2-{i:04d}-{species}.json",
                    dict(block=full._signature(block), species=species),
                )["indices"]
                if len(indices) != len(acc.grid) or not all(
                    type(j) is int and 0 <= j < key["rows"] for j in indices
                ):
                    raise ValueError(f"{path}: invalid peak indices.")
                peaks[species] = [[c, indices[c]] for c in selected[i][species]]
        blocks.append(dict(block, peak_rows=peaks))
    meta = run["metadata"]
    if len(blocks) != int(meta["irene_blocks"]) or not isclose(
        fsum(b["key"]["seconds"] for b in blocks), seconds, rel_tol=0, abs_tol=1e-7
    ):
        raise ValueError(f"{name}: incomplete mission.")
    probes = {}
    for species, acc in accs.items():
        code = "AP9" if species == "proton" else "AE9"
        peak = np.asarray(run["spectra"][species + " maximum_flux"]["y"])
        probe = run["mission_peaks"][species]
        if (acc.rows != int(meta["irene_total_samples"])
                or not np.array_equal(acc.fluence, run["spectra"][species + " mission_fluence"]["y"])
                or not np.array_equal(acc.fluence / seconds, run["spectra"][species + " mean_flux"]["y"])
                or np.any(peak < acc.peak)
                or np.count_nonzero(peak > acc.peak) != probe["changed_channels"]
                or probe["offset_s"] != 0.5
                or acc.flux_files.hexdigest() != meta[code + "_irene_sha256_of_flux_file_digests"]
                or acc.adiabat_files.hexdigest() != meta[code + "_irene_sha256_of_adiabat_file_digests"]):
            raise ValueError(f"{name} {species}: reductions disagree with Step 4.3.")
        probes[species] = {k: probe[k] for k in ("rows", "flux_sha256", "adiabat_sha256")}
    return dict(orbit=run["orbit"], mission=run["mission"], kp=config.kp,
                model=run["model"], probes=probes, blocks=blocks)


def pack(folder: Path, output: Path) -> str:
    if output.suffix.lower() != ".json":
        raise ValueError("IRENE midpoint replay requires an uncompressed .json.")
    matrix = _read(folder / "irene_43_matrix_v3.json", AP9_INDEX)
    cases = {o: _case(folder, o, matrix["runs"][o + "2"]) for o in ORBITS}
    write_new_json_report(output, dict(
        schema="radar.irene.step43.midpoints.1", index_sha256=AP9_INDEX, cases=cases,
    ))
    return sha256(output.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(pack(args.folder, args.output))


if __name__ == "__main__":
    main()
