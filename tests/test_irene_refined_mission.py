"""Fast full-mission trajectory and replay contracts; no native CLI or user archive."""

from collections.abc import Iterator
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pytest

from radar.core.profiles import DEFAULT_ENGINEERING_PROFILE
from radar.core.project import CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig
from radar.core.types import SpectrumCompleteness
from radar.erb import ErbModelInput, ErbModelResult, irene, irene_mission, irene_replay
from radar.erb.constants import ERB_SECONDS_PER_YEAR
from radar.erb.irene_io import IreneSamples
from radar.erb.irene_replay import IreneBlockReplay
from radar.report_io import write_new_json_report
from scripts import check_irene_full as full
from scripts import irene_peak_rows, pack_irene_blocks46
from scripts.audit_irene_full import BLOCKS


Array = NDArray[np.float64]
Maps = tuple[IreneSamples, IreneSamples]


def _config() -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(2026, 1),
        orbit=OrbitConfig.circular(35786, 0),
        methodology=MethodologyConfig(profile=DEFAULT_ENGINEERING_PROFILE),
        irene_full_mission=True,
    )


def _blocks(
    orbit: OrbitConfig, epoch: float, seconds: float, *, block_rows: int
) -> Iterator[irene_mission.MissionBlock]:
    assert block_rows == 10000
    # Unequal time cells and a clipped tail. The proton winner needs the
    # first sample from the next block to complete its bracket.
    widths = np.array([1000.0, seconds - 1017, 17.0])
    times = np.cumsum(widths) - widths / 2
    for part in (slice(0, 1), slice(1, 3)):
        yield irene_mission.MissionBlock(
            irene._positions_at_seconds(orbit, epoch, times[part]), widths[part]
        )


def _maps(
    positions: Array, ap: tuple[float, ...], ae: tuple[float, ...], **kwargs: object
) -> Maps:
    def sample(values: Array) -> IreneSamples:
        n = len(values)
        return IreneSamples(
            values, np.ones(n), np.zeros(n, bool),
            sha256(values.tobytes()).hexdigest(), sha256(positions.tobytes()).hexdigest(),
        )

    n = len(positions)
    if n > 6:
        return sample(np.full((n, len(ap)), 10.0)), sample(np.full((n, len(ae)), 13.0))
    times = (positions[:, 0] - 61041.0) * 86400
    ap9 = np.repeat(np.where(times < 1000, 1 + times / 1000, 1)[:, None], len(ap), axis=1)
    ae9 = np.repeat((times / ERB_SECONDS_PER_YEAR)[:, None], len(ae), axis=1)
    return sample(ap9), sample(ae9)


@pytest.mark.parametrize("scale", [0, -1, 1.0, True, 3, None])
def test_bad_scale(scale: Any) -> None:
    with pytest.raises(ValueError, match="scale"):
        irene.IreneMissionErbModel(scale=scale)


@pytest.mark.parametrize("scale", [1, 2])
def test_bisection_and_zero_weight_probe_times(monkeypatch: pytest.MonkeyPatch, scale: int) -> None:
    calls: list[Array] = []

    def run(positions: Array, *args: Any, **kwargs: Any) -> Maps:
        calls.append(positions)
        return _maps(positions, *args, **kwargs)

    monkeypatch.setattr(irene_mission, "mission_blocks", _blocks)
    monkeypatch.setattr(irene, "run_irene", run)
    cfg = _config()
    model = irene.IreneMissionErbModel(scale=scale)
    result = model.calculate(ErbModelInput(cfg))
    meta = dict(result.method_metadata)
    assert irene.IreneMissionErbModel().scale == 1
    assert (meta["irene_time_scale"], meta["irene_blocks"]) == (str(scale), "2")
    assert int(meta["irene_block_rows"]) == 10000 * scale
    assert int(meta["irene_total_samples"]) == 3 * scale
    assert float(meta["irene_quadrature_weight_sum_s"]) == ERB_SECONDS_PER_YEAR
    assert "irene_blocks_sha256" not in meta
    assert len(calls) == 3
    for actual, parent in zip(
        calls[:-1], _blocks(cfg.orbit, 61041, ERB_SECONDS_PER_YEAR, block_rows=10000), strict=True
    ):
        expected = full._refine(cfg.orbit, 61041, parent) if scale == 2 else parent
        np.testing.assert_array_equal(actual, expected.positions)
    probes = (calls[-1][:, 0] - 61041) * 86400
    for sign in (-1, 1):
        assert np.min(np.abs(probes - (86400 + sign / scale))) < 1e-6
    mp, pp, fp, me, pe, fe = result.spectra
    np.testing.assert_allclose(fp.y, ERB_SECONDS_PER_YEAR + 500, rtol=1e-12)
    np.testing.assert_allclose(mp.y, 1 + 500 / ERB_SECONDS_PER_YEAR, rtol=1e-12)
    np.testing.assert_allclose(fe.y, ERB_SECONDS_PER_YEAR / 2, rtol=1e-12)
    np.testing.assert_allclose(me.y, 0.5, rtol=1e-12)
    assert set(pp.y) == {10.0} and set(pe.y) == {13.0}
    assert all(s.completeness is SpectrumCompleteness.INCOMPLETE for s in result.spectra)
    for peak in (pp, pe):
        params = dict(peak.transformation_chain[0].parameters)
        assert params["irene_peak_utc_offset_s"] == str(1 / scale)
        assert params["irene_peak_extra_weight_s"] == "0"
    key = "irene_secondary_fallback" if scale == 2 else "irene_secondary_source"
    assert meta["AP9_" + key] == "linear_adaptive_midpoints"


def test_replay_is_opt_in_and_pinned(tmp_path: Path) -> None:
    p = tmp_path / "not_approved.json"
    cfg = _config()
    version = irene.IreneMissionErbModel.version
    with pytest.raises(ValueError, match="SHA-256"):
        IreneBlockReplay(p, "abc")
    replay = IreneBlockReplay(p, "0" * 64)
    with pytest.raises(ValueError, match="Unapproved"):
        replay.open(cfg, version)
    with pytest.raises(ValueError, match="scale=2"):
        irene.IreneMissionErbModel(replay=replay)
    with pytest.raises(ValueError, match="parent rows"):
        irene.IreneMissionErbModel(scale=2, block_rows=5000, replay=replay)
    with pytest.raises(ValueError, match="block size"):
        irene.IreneMissionErbModel(scale=2, block_rows=200001)


def _pack(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[IreneBlockReplay, ErbModelResult]:
    cfg = _config()
    epoch, seconds = 61041, ERB_SECONDS_PER_YEAR
    monkeypatch.setattr(irene_mission, "mission_blocks", _blocks)
    monkeypatch.setattr(irene, "run_irene", _maps)
    monkeypatch.setattr(full, "run_irene", _maps)
    monkeypatch.setattr(full, "_setup", lambda _: (cfg, epoch, seconds))
    monkeypatch.setitem(BLOCKS, "GEO", 2)
    result = irene.IreneMissionErbModel(scale=2).calculate(ErbModelInput(cfg))
    archive = folder / "irene_full_20261226"
    blocks = []
    for i, parent in enumerate(_blocks(cfg.orbit, epoch, seconds, block_rows=10000)):
        cell = full._refine(cfg.orbit, epoch, parent)
        key = full._key("GEO", 2, i, cell)
        block = full._part(archive / "GEO-2" / f"{i:04d}.json", key, cell)
        blocks.append((cell, block))
    for i, winners in irene_peak_rows.winners(archive, "GEO", 2).items():
        cell, block = blocks[i]
        for species in winners:
            knots, grid = full.SPECIES[species]
            samples = _maps(cell.positions, irene.AP9_KNOTS_MEV, irene.AE9_KNOTS_MEV)
            data = samples[0 if species == "proton" else 1]
            acc = irene._MissionIntegral(knots, grid)
            rows = acc._expand(data, len(cell.seconds)).argmax(axis=0).tolist()
            record = dict(key=dict(block=full._signature(block), species=species), indices=rows)
            write_new_json_report(
                folder / "irene_43_rows" / f"GEO-2-{i:04d}-{species}.json",
                dict(record, sha256=full._signature(record)),
            )
    run: full.Record = dict(
        orbit=asdict(cfg.orbit), mission=asdict(cfg.mission), scale=2,
        model=irene.IreneMissionErbModel.version, status="INCOMPLETE", normative_export_allowed=False,
        metadata=dict(result.method_metadata), spectra={}, mission_peaks={},
    )
    for k, species in enumerate(full.SPECIES):
        for j, kind in enumerate(("mean_flux", "maximum_flux", "mission_fluence")):
            s = result.spectra[3 * k + j]
            run["spectra"][species + " " + kind] = dict(y=s.y)
            if j == 1:
                params = dict(s.transformation_chain[0].parameters)
                run["mission_peaks"][species] = dict(
                    rows=int(params["irene_peak_extra_samples"]), offset_s=0.5,
                    flux_sha256=params["irene_peak_flux_sha256"],
                    adiabat_sha256=params["irene_peak_adiabat_sha256"],
                    changed_channels=len(s.y),
                )
    write_new_json_report(folder / "irene_43_GEO_2_v3.json", run)
    matrix = dict(
        status="INCOMPLETE", normative_export_allowed=False,
        runs={"GEO2": full._signature(run)},
    )
    path = folder / "irene_43_matrix_v3.json"
    write_new_json_report(path, matrix)
    index = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(pack_irene_blocks46, "AP9_INDEX", index)
    monkeypatch.setattr(pack_irene_blocks46, "ORBITS", ("GEO",))
    monkeypatch.setattr(irene_replay, "_INDEX_SHA256", index)
    bundle = folder / "bundle.json"
    digest = pack_irene_blocks46.pack(folder, bundle)
    monkeypatch.setattr(irene_replay, "_APPROVED_SHA256", digest)
    return IreneBlockReplay(bundle, digest), result


def test_replay_recomputes_only_probes_and_is_exact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    replay, direct = _pack(tmp_path, monkeypatch)
    assert b'"spectra"' not in replay.path.read_bytes()
    calls: list[int] = []

    def observe(positions: Array, *args: Any, **kwargs: Any) -> Maps:
        calls.append(len(positions))
        return _maps(positions, *args, **kwargs)

    monkeypatch.setattr(irene, "run_irene", observe)
    model = irene.IreneMissionErbModel(scale=2, replay=replay)
    replayed = model.calculate(ErbModelInput(_config()))
    assert len(calls) == 1 and calls[0] > 6
    for actual, expected in zip(replayed.spectra, direct.spectra, strict=True):
        assert actual.x == expected.x and actual.y == expected.y
    meta = dict(replayed.method_metadata)
    assert meta.pop("irene_blocks_sha256") == replay.sha256
    assert meta.pop("irene_midpoints") == "verified_block_replay"
    assert meta == dict(direct.method_metadata)


def test_wrong_mission_or_corrupt_archive_never_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    replay, _ = _pack(tmp_path, monkeypatch)
    cfg = _config()
    version = irene.IreneMissionErbModel.version
    for changed in (
        replace(cfg, mission=MissionConfig(2027, 1)),
        replace(cfg, mission=MissionConfig(2026, 2)),
        replace(cfg, orbit=OrbitConfig.circular(35785, 0)),
        replace(cfg, kp=4),
    ):
        with pytest.raises(ValueError, match="No matching"):
            replay.open(changed, version)
    with pytest.raises(ValueError, match="No matching"):
        replay.open(cfg, "other")
    with pytest.raises(ValueError, match="full engineering"):
        replay.open(replace(cfg, irene_full_mission=False), version)
    other = tmp_path / "changed.json"
    write_new_json_report(other, dict())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replace(replay, path=other).open(cfg, version)


@pytest.mark.parametrize("changed", ["positions", "seconds", "grid", "probes"])
def test_changed_inputs_detected_even_when_counts_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, changed: str
) -> None:
    replay, _ = _pack(tmp_path, monkeypatch)
    model = irene.IreneMissionErbModel(scale=2, replay=replay)
    if changed == "probes":
        def different(*args: Any, **kwargs: Any) -> Maps:
            ap, ae = _maps(*args, **kwargs)
            return ap, replace(ae, adiabat_sha256="0" * 64)

        monkeypatch.setattr(irene, "run_irene", different)
    elif changed == "grid":
        monkeypatch.setattr(irene, "AP9_MEV", irene.AP9_MEV[1:])
    else:
        original = irene_mission.bisect_mission_block

        def different_cell(*args: Any) -> irene_mission.MissionBlock:
            cell = original(*args)
            if changed == "positions":
                cell.positions[0, 1] += 1e-7
            else:
                cell.seconds[0] += 1e-7
                cell.seconds[1] -= 1e-7
            return cell

        monkeypatch.setattr(irene_mission, "bisect_mission_block", different_cell)
    with pytest.raises(ValueError, match="mismatch"):
        model.calculate(ErbModelInput(_config()))
