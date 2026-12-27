"""Step 4.5: primary Al transport, separate zero-shield and Si count checks."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose, isfinite
from pathlib import Path

from radar.core.constants import (
    DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as GCR_GRID,
    DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV as SEP_GRID,
)
from radar.core.profiles import AE8_AP8_FIELDS_DOCUMENT
from radar.core.spectra import ShieldingDescriptor, Spectrum1D
from radar.core.types import (
    AssessmentMode,
    LetSpectrumRole,
    Particle,
    RadiationProductKind,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumLocation,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.erb import mcilwain
from radar.erb.model import AE8_AP8_MAP_DATASET_REFS, ERB_WOLF_DATASET_REF, _erb_spectrum
from radar.erb.shielding import (
    calculate_erb_electron_shielding_spectrum as electrons,
    calculate_erb_proton_shielding_spectrum as trapped,
)
from radar.gcr.shielding import calculate_gcr_proton_shielding_spectrum as gcr
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.shielding.primary_transport import _source_integral, _source_support
from radar.shielding.proton_al import shield_proton_spectrum_primary_through_al as csda
from radar.shielding.proton_al_survival import (
    apply_proton_nonelastic_survival_to_primary_spectrum as survive,
)
from radar.shielding.proton_let_diagnostic import calculate_proton_let_diagnostic
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.shielding.sep_proton import calculate_sep_proton_shielding_spectrum as sep
from radar.validation import proton_grid_sources as saved
from radar.validation.report_io import write_new_json_report
from radar.validation.source_grid_matrix import LET_THRESHOLDS, SHIELDS, _pins
from scripts import stage45_erb_inputs as erb
from scripts import stage45_sources
from scripts.check_irene_mean_al import SECONDS, _sources
from scripts.stage4_secondary_batch_operator import Row, digest

MATRIX_FILE = stage45_sources.GUARDS_FILE
MATRIX = stage45_sources.GUARDS_SHA
FLOOR_FILE = "s48_m1_floor_guards.json"
FLOOR = "e210a70c7e4394cf0251eb99a1ae3fc97150cc51c68995b11bc321ea6fd74c2b"
MISSING = {84, 85, 86, 87, 88, 89, 91}
IONS = {"gcr": set(range(2, 93)), "sep": {2, *range(6, 29)}}
Key = tuple[str, str, str, int]


def _balance(a: float, b: float) -> None:
    if not isfinite(a) or not isfinite(b) or min(a, b) < 0 or not isclose(a, b, rel_tol=1e-11):
        raise ValueError(f"Particle balance failed: {a} versus {b}.")


def _ion(row: Row, source: Row) -> bool:
    """Audit the original CATIMA ledger. Unavailable pairs never pass as zeros."""
    src, mode, z, d = (row[k] for k in ("source", "mode", "z", "shield_g_cm2"))
    if (
        row["status"] != "INCOMPLETE"
        or row["key"] != f"{src}:{mode}:{z}"
        or row["integral_unit"] != source["integral_unit"]
    ):
        raise ValueError("Invalid ion identity.")
    if src == "gcr" and z in MISSING:
        if (
            row["missing_pair"] is not True
            or row["values"] is not None
            or source["integral"] != 0
            or any(source["product"]["spectrum"]["y"])
            or row["source_exactly_zero_on_declared_grid"] is not True
        ):
            raise ValueError("Missing ion was dropped or filled.")
        return False
    if (
        row["metadata_verified"] is not True
        or row["missing_pair"] is not False
        or row["zero_energy_identity"] is not (True if d == 0 else None)
    ):
        raise ValueError("Missing ion metadata or zero identity.")
    v = row["values"]
    _balance(v["source_integral"], source["integral"])
    _balance(
        v["source_integral"],
        fsum(
            (
                v["outside_al_domain_integral"],
                v["unresolved_low_residual_integral"],
                v["supported_exit_integral"],
            )
        ),
    )
    _balance(
        v["supported_exit_integral"],
        fsum(
            (
                v["represented_integral"],
                v["below_output_window_integral"],
                v["above_output_window_integral"],
            )
        ),
    )
    _balance(
        v["supported_exit_integral"], v["mapped_let_integral"] + v["outside_si_domain_integral"]
    )
    if not d:
        _balance(v["source_integral"], v["represented_integral"])
    last = v["mapped_let_integral"]
    for t in LET_THRESHOLDS:
        val = v[f"let_ge_{t:g}"]
        if not (0 <= val <= last * (1 + 1e-12)):
            raise ValueError("Non-nested ion LET thresholds.")
        last = val
    return True


def _check_m1_proton(s: Spectrum1D) -> None:
    """Require the model convention at both the source and the orbital step."""
    steps = s.transformation_chain
    if (
        s.source not in (RadiationSource.GCR, RadiationSource.SEP)
        or s.particle is not Particle.PROTON
        or len(steps) < 2
        or steps[-1].name != "geomagnetic_penetration"
        or steps[-1].version != MISSION_ACCESS_VERSION
        or dict(steps[-1].parameters).get("zh2_rest_energy_mev") != "938"
    ):
        raise ValueError("Expected M1 proton access using Zh.2 with 938 MeV.")
    if s.source is RadiationSource.GCR and (
        s.model_reference is None
        or s.model_reference.version != OST_GCR_SOURCE_VERSION
        or steps[0].name != "gcr_source_spectrum"
        or steps[0].version != OST_GCR_SOURCE_VERSION
        or dict(steps[0].parameters).get("ost_v2_v3_rest_energy_mev") != "938"
    ):
        raise ValueError("Expected current M1 GCR source using V.2-V.3 with 938 MeV.")


def _mission(folder: Path) -> tuple[dict[Key, Spectrum1D], Row]:
    archive = saved._read_report(
        folder / MATRIX_FILE,
        MATRIX,
        saved.MAX_COMPRESSED_BYTES,
        saved.MAX_DECODED_BYTES,
    )
    raw = (folder / FLOOR_FILE).read_bytes()
    if sha256(raw).hexdigest() != FLOOR:
        raise ValueError("Wrong CATIMA subfloor archive.")
    floor = json.loads(raw)
    if (
        archive["implementation_and_input_sha256"] != _pins()
        or floor["matrix_sha256"] != MATRIX
        or floor["he_recomputed_on_mission"] is not True
        or floor["bundle_sha256"] != archive["bundle_sha256"]
        or archive["time_multiplier"] != "none"
        or archive["gcr_lag_boundary_grid"] is not True
    ):
        raise ValueError("Mismatched 4.5 inputs.")
    witness = {
        (r["orbit"], r["source"], r["mode"], r["z"], r["shield_g_cm2"]): r
        for r in floor["individual"]
    }
    inputs: dict[Key, Spectrum1D] = {}
    seen = set()
    supported = zero = pairs = 0
    for scenario in archive["scenarios"]:
        orbit = scenario["scenario"]
        for state in scenario["levels"]:
            level = state["level"]
            source = {r["key"]: r for r in state["on_orbit_sources"]}
            for case in state["hze_cases"]:
                key = (orbit, case["source"], case["mode"], case["z"], case["shield_g_cm2"])
                seen.add((level, *key))
                if not _ion(case, source[case["key"]]):
                    continue
                supported += 1
                zero += int(case["shield_g_cm2"] == 0)
                if level == 4:
                    _balance(
                        case["values"]["supported_exit_integral"], witness[key]["supported_exit"]
                    )
                    pairs += 1
            if level in (2, 4):
                for r in source.values():
                    if r["product"]["spectrum"]["particle"] == "proton":
                        s = saved.spectrum_from_json(r["product"]["spectrum"])
                        _check_m1_proton(s)
                        assert s.assessment_mode is not None
                        inputs[s.source.value, orbit, s.assessment_mode.value, level] = s
    wanted = {
        (orbit, src, mode, z, d)
        for src, ions in IONS.items()
        for orbit, mode, z, d in product(erb.ORBITS, erb.PRODUCTS, ions, SHIELDS)
    }
    if (
        len(floor["individual"]) != len(wanted)
        or set(witness) != wanted
        or seen != {(level, *k) for level in (1, 2, 4) for k in wanted}
        or (supported, zero, pairs) != (11664, 1944, 3888)
    ):
        raise ValueError("Incomplete matrix of CATIMA balances.")
    return inputs, dict(
        archive_sha256=MATRIX,
        floor_sha256=FLOOR,
        audited_balances=supported,
        zero_energy_identity=zero,
        missing_pairs=len(seen) - supported,
        highest_level_floor_checks=pairs,
        levels=[1, 2, 4],
    )


def _historical(row: Row) -> Spectrum1D:
    """Rebuild the typed v5 contract with this very orbit's native bin edges and warnings."""
    meta = row["sampling"]
    particle = Particle(meta["particle"])
    kind = RadiationProductKind(meta["product_kind"])
    return _erb_spectrum(
        energies_mev=tuple(row["x"]),
        values=tuple(row["y"]),
        bin_edges=tuple(row["edges"]),
        quantity=(
            SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
            if kind is RadiationProductKind.MAXIMUM_FLUX
            else SpectrumQuantity.DIFFERENTIAL_FLUENCE
        ),
        y_unit=Unit(row["unit"]),
        particle=particle,
        product_kind=kind,
        mission_seconds=SECONDS,
        model=f"ae8_ap8_mcilwain:{particle.value}:{kind.value}",
        version=mcilwain.McIlwainAe8Ap8ErbModel.version,
        document_refs=(mcilwain.McIlwainAe8Ap8ErbModel.document, AE8_AP8_FIELDS_DOCUMENT),
        dataset_refs=(*AE8_AP8_MAP_DATASET_REFS[particle], ERB_WOLF_DATASET_REF),
        transformation_name="ae8_ap8_orbit_spectrum",
        sampling_parameters=tuple((k, v) for k, v in meta.items() if k.startswith("radbelt_")),
        completeness=SpectrumCompleteness.INCOMPLETE,
        incomplete_reasons=tuple(row["incomplete_reasons"]),
    )


def _belts() -> dict[Key, Spectrum1D]:
    result: dict[Key, Spectrum1D] = {}
    for (model, orbit), run in erb.refined_runs().items():
        spectra = run["spectra"]
        typed = (
            _sources(orbit, spectra)
            if model == "ap9"
            else {k: _historical(v) for k, v in spectra.items()}
        )
        for mode, kind in erb.PRODUCTS.items():
            result[model, orbit, mode, 1] = typed["proton " + kind]
            result[model.replace("ap", "ae"), orbit, mode, 1] = typed["electron " + kind]
    return result


def _metadata(before: Spectrum1D, after: Spectrum1D, d: float, *, let: bool = False) -> None:
    fixed: tuple[str, ...] = (
        "particle",
        "source",
        "species",
        "assessment_mode",
        "temporal_basis",
        "angular_basis",
        "mission_duration_s",
    )
    if not let:
        fixed += ("x_unit", "y_unit", "axis_kind", "quantity", "let_role")
    old, new = before.model_reference, after.model_reference
    chain = before.transformation_chain
    if (
        after.location is not SpectrumLocation.BEHIND_SHIELD
        or after.shielding != ShieldingDescriptor("aluminium", d)
        or any(getattr(after, k) != getattr(before, k) for k in fixed)
        or len(after.transformation_chain) <= len(chain)
        or after.transformation_chain[: len(chain)] != chain
        or not set(before.incomplete_reasons) <= set(after.incomplete_reasons)
        or old is None
        or new is None
        or not set(old.dataset_refs) <= set(new.dataset_refs)
    ):
        raise ValueError("Transport metadata changed.")
    if not d:
        if (
            after.incomplete_reasons != before.incomplete_reasons
            or after.completeness != before.completeness
            or new.dataset_refs != old.dataset_refs
        ):
            raise ValueError("Zero transport added or lost provenance or blockers.")
    if let:
        expected = (
            Unit.DIFFERENTIAL_LET_FLUX
            if before.assessment_mode is AssessmentMode.PEAK
            else Unit.DIFFERENTIAL_LET_FLUENCE
        )
        if after.let_role is not LetSpectrumRole.PROTON_DIAGNOSTIC or after.y_unit is not expected:
            raise ValueError("Invalid diagnostic proton LET metadata.")


def _zero(s: Spectrum1D, tables: ShieldingNormativeTables) -> None:
    if s.particle is Particle.ELECTRON:
        outputs: tuple[Spectrum1D, ...] = (
            electrons(spectrum=s, tables=tables, thickness_g_cm2=0.0).primary,
        )
    else:
        result = (
            gcr(spectrum=s, tables=tables, thickness_g_cm2=0.0)
            if s.source is RadiationSource.GCR
            else sep(spectrum=s, tables=tables, thickness_g_cm2=0.0)
            if s.source is RadiationSource.SEP
            else trapped(spectrum=s, tables=tables, thickness_g_cm2=0.0)
        )
        outputs = (result.primary, result.primary_survived, result.total, result.secondary)
    for i, out in enumerate(outputs):
        desired = (0.0,) * len(s.x) if i == 3 else s.y
        if (out.x, out.y, out.bin_edges, out.ordinate_basis) != (
            s.x,
            desired,
            s.bin_edges,
            s.ordinate_basis,
        ):
            raise ValueError("Zero shield changed the incident spectrum or produced secondaries.")
        _metadata(s, out, 0.0)


def _window(s: Spectrum1D, out: Spectrum1D, d: float, tables: ShieldingNormativeTables) -> Row:
    """One inverse image of the whole exit window, independent of the sum over output bins."""
    table = tables.proton_al_range if s.particle is Particle.PROTON else tables.electron_al_range
    assert table is not None and out.bin_edges is not None
    a, b = _source_support(s)
    if not table.energy_mev[0] <= a < b <= table.energy_mev[-1]:
        raise ValueError("Entrance support outside the range table.")

    def incoming(e: float) -> float:
        clipped = max(table.energy_mev[0], min(e, table.energy_mev[-1]))
        distance = min(table.range_at_energy(clipped) + d, table.range_g_cm2[-1])
        return min(b, max(a, table.energy_at_range(distance)))

    floor = incoming(table.energy_mev[0])
    lo, hi = incoming(out.bin_edges[0]), incoming(out.bin_edges[-1])
    values = [_source_integral(s, u, v) for u, v in ((a, floor), (floor, lo), (lo, hi), (hi, b))]
    _balance(fsum(values), s.integral_conserved())
    _balance(values[2], out.integral_conserved())
    return dict(
        exit_window_mev=[out.bin_edges[0], out.bin_edges[-1]],
        covered_input_mev=[lo, hi],
        below_range_floor_or_stopped=values[0],
        below_exit_window=values[1],
        represented_csda=values[2],
        above_exit_window=values[3],
    )


def _positive(s: Spectrum1D, d: float, tables: ShieldingNormativeTables) -> tuple[Row, Spectrum1D]:
    if s.particle is Particle.ELECTRON:
        raw = out = electrons(spectrum=s, tables=tables, thickness_g_cm2=d).primary
    else:
        grid = {RadiationSource.GCR: GCR_GRID, RadiationSource.SEP: SEP_GRID}.get(s.source)
        raw = csda(
            spectrum=s,
            table=tables.proton_al_range,
            thickness_g_cm2=d,
            output_energy_centers_mev=grid,
            reconstruct_bins=s.bin_edges is not None,
        )
        out = survive(
            spectrum=s,
            stopping_table=tables.proton_al_range,
            cross_section_table=tables.al27_nonelastic_xs,
            thickness_g_cm2=d,
            output_energy_centers_mev=grid,
            reconstruct_bins=s.bin_edges is not None,
        )
        _metadata(s, raw, d)
        if (
            raw.x != out.x
            or raw.bin_edges != out.bin_edges
            or any(not 0 <= v <= u for u, v in zip(raw.y, out.y, strict=True))
        ):
            raise ValueError("Invalid nonelastic survival.")
    _metadata(s, out, d)
    entry = _window(s, raw, d, tables)
    entry.update(
        shield_g_cm2=d,
        integral=out.integral_conserved(),
        nodes=len(out.x),
        nonelastic_reduction=raw.integral_conserved() - out.integral_conserved(),
        reasons=list(out.incomplete_reasons),
    )
    if s.particle is Particle.PROTON:
        result = calculate_proton_let_diagnostic(out, tables.proton_si_let)
        if (
            result.spectrum is None
            or result.covered_energy_integral is None
            or result.omitted_energy_integral is None
        ):
            raise ValueError("Missing diagnostic proton LET.")
        _metadata(out, result.spectrum, d, let=True)
        _balance(result.spectrum.integral_conserved(), result.covered_energy_integral)
        _balance(
            out.integral_conserved(),
            result.covered_energy_integral + result.omitted_energy_integral,
        )
        entry.update(
            proton_let_covered=result.covered_energy_integral,
            proton_let_omitted=result.omitted_energy_integral,
        )
    return entry, out


def _pair(a: Spectrum1D, b: Spectrum1D) -> Row:
    if (
        a.bin_edges != b.bin_edges
        or b.bin_edges is None
        or a.y_unit is not b.y_unit
        or a.source is not b.source
        or a.assessment_mode is not b.assessment_mode
        or a.x != b.x
        or a.shielding != b.shielding
    ):
        raise ValueError("Compare only like primary spectra on identical bins.")
    old, new = a.integral_conserved(), b.integral_conserved()
    l1 = fsum(
        abs(x - y) * (v - u)
        for x, y, u, v in zip(a.y, b.y, b.bin_edges[:-1], b.bin_edges[1:], strict=True)
    )
    # Each common channel has an identical width on both grids; compare
    # densities directly. Never award a pass to an empty pair.
    positive = joint_zeros = 0
    failures: list[Row] = []
    worst: Row | None = None
    for i, (x, y) in enumerate(zip(a.y, b.y, strict=True)):
        if x == y == 0:
            joint_zeros += 1
            continue
        delta = abs(x - y) / y if y else None
        record: Row = dict(
            center_mev=a.x[i],
            edges_mev=b.bin_edges[i : i + 2],
            coarse=x,
            refined=y,
            percent=100 * delta if delta is not None else None,
        )
        if x and y:
            positive += 1
            if worst is None or record["percent"] > worst["percent"]:
                worst = record
        if delta is None or delta >= 0.01:
            failures.append(record)
    return dict(
        integral_percent=100 * abs(old - new) / new if new else None,
        l1_percent=100 * l1 / new if new else None,
        bin_density_unit=b.y_unit.value,
        both_positive_bins=positive,
        both_zero_bins=joint_zeros,
        zero_transitions=len(b.x) - positive - joint_zeros,
        worst_positive_bin=worst,
        failed_bins=failures,
        status="UNSCORED"
        if old == new == 0
        else "PASSED"
        if new and abs(old - new) / new < 0.01
        else "FAILED",
    )


def build_report() -> Row:
    inputs, ions = _mission(erb.OUTPUTS / "validation")
    inputs.update(_belts())
    rows = stage45_sources.load_rows()
    references = {(r["source"], r["orbit"], r["mode"], r["level"]): r for r in rows}
    if len(inputs) != 48 or len(references) != 36 or not references.keys() <= inputs.keys():
        raise ValueError("Different proton and electron rosters.")
    tables = load_normative_shielding_tables(include_hze=False)
    outputs: list[Row] = []
    pairs: list[Row] = []
    previous: dict[tuple[str, str, str, float], Spectrum1D] = {}
    for key, s in sorted(inputs.items()):
        src, orbit, mode, level = key
        h = digest((s.x, s.y))
        if s.particle is Particle.PROTON:
            r = references[key]
            if (
                r["xy_sha256"] != h
                or r["edges_mev"] != s.bin_edges
                or r["incident_unit"] != s.y_unit.value
                or r["ordinate_basis"] != s.ordinate_basis.value
            ):
                raise ValueError("Primary and secondary entrance data disagree.")
        if (
            s.location is not SpectrumLocation.ON_ORBIT
            or s.assessment_mode != AssessmentMode(mode)
            or s.mission_duration_s != (None if mode == "peak" else SECONDS)
        ):
            raise ValueError("Unmatched mission contract.")
        _zero(s, tables)
        cases = []
        for d in SHIELDS[1:]:
            case, out = _positive(s, d, tables)
            cases.append(case)
            k = (src, orbit, mode, d)
            if level == 2:
                previous[k] = out
            if level == 4:
                pairs.append(
                    dict(
                        source=src,
                        orbit=orbit,
                        mode=mode,
                        shield_g_cm2=d,
                        **_pair(previous[k], out),
                    )
                )
        outputs.append(
            dict(
                source=src,
                orbit=orbit,
                mode=mode,
                level=level,
                xy_sha256=h,
                particle=s.particle.value,
                incident_unit=s.y_unit.value,
                incident_ordinate_basis=s.ordinate_basis.value,
                integral_unit="cm^-2 s^-1" if mode == "peak" else "cm^-2",
                incident_integral=s.integral_conserved(),
                native_support_mev=_source_support(s),
                zero_identity=True,
                metadata_verified=True,
                positive=cases,
            )
        )
    return dict(
        schema="radar.stage4.primary_identity.v1",
        status="INCOMPLETE",
        normative_export_allowed=False,
        physical_accuracy_verified=False,
        ap8_index=erb.AP8_INDEX,
        ap9_index=erb.AP9_INDEX,
        gcr_version=OST_GCR_SOURCE_VERSION,
        orbit_access_version=MISSION_ACCESS_VERSION,
        ost_v2_v3_zh2_rest_energy_mev=938.0,
        mission_s=SECONDS,
        time_multiplier="none",
        scope="Primary spectra only. Positive proton outputs include survival, not secondaries. "
        "LET uses the covered primary counts only. No physical qualification.",
        catima=ions,
        rows=outputs,
        source_grid_comparisons=pairs,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new report path.")
    report = build_report()
    write_new_json_report(args.output, report)
    print(report["catima"], "zero checks", len(report["rows"]))
    print(
        [
            x
            for x in report["source_grid_comparisons"]
            if x["status"] != "PASSED" or x["failed_bins"]
        ]
    )
