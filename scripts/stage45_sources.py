"""Step 4.5: full-mission GCR, SEP, AP8 and AP9 incident proton roster."""

from __future__ import annotations

from math import isclose, pi
from pathlib import Path

from radar.core.constants import DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV
from radar.core.products import SpectrumProduct
from radar.core.types import AssessmentMode, RadiationProductKind
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.geomagnetic.ost_penetration import OST_GEOMAGNETIC_PENETRATION_MODEL
from radar.validation import proton_grid_sources as saved
from radar.validation import source_grid_matrix as matrix
from scripts import check_secondary_mission45 as gcr
from scripts import stage45_erb_inputs as erb
from scripts.stage4_secondary_batch_inputs import VERSIONS, validate
from scripts.stage4_secondary_batch_operator import Row, digest

# GCR v8 and Zh.2 v4. The v4/v3 source matrix remains an archive, not a
# fallback: identical scenario labels do not imply identical proton inputs.
GUARDS_FILE = "s48_m1_v8_guards.json.gz"
GUARDS_SHA = "f52b15d62e3df1bd9f58dc507120da35a3d3e7d0ea8ee37943086576ebba65b9"


def _sep(record: Row, mode: AssessmentMode, level: int, operator: Row) -> SpectrumProduct:
    raw = record["product"]
    s = saved.spectrum_from_json(raw["spectrum"])
    validate(s, "sep", mode.value, raw["kind"])
    product = SpectrumProduct(RadiationProductKind(raw["kind"]), s, raw["label"])
    peak = mode is AssessmentMode.PEAK
    names: tuple[str, ...] = ("sep_normative_source_spectrum",)
    if peak:
        names += ("directional_to_omnidirectional_4pi",)
    steps = s.transformation_chain
    if (
        tuple(t.name for t in steps) != names + ("geomagnetic_penetration",)
        or steps[0].version != VERSIONS["sep"]
        or s.x != matrix.refine_grid(DEFAULT_SEP_PROTON_PIPELINE_ENERGY_GRID_MEV, level)
        or record["integral_unit"] != ("cm^-2 s^-1" if peak else "cm^-2")
        or not isclose(record["integral"], matrix._integral(product), rel_tol=2e-13)
    ):
        raise ValueError("Invalid SEP grid, source steps or integral.")
    source = dict(steps[0].parameters)
    if (
        source["table_product"] != ("peak_flux" if peak else "fluence")
        or source["coefficient_model"] != "ost_134_1044_2007"
        or float(source["exceedance_probability"]) != 0.1
        or (peak and float(dict(steps[1].parameters)["solid_angle_sr"]) != 4 * pi)
    ):
        raise ValueError("Invalid SEP parameters or angular normalization.")
    meta = dict(steps[-1].parameters)
    trace = [
        [k.removeprefix("operator_"), v]
        for k, v in steps[-1].parameters
        if k.startswith("operator_")
    ]
    if (
        steps[-1].version != MISSION_ACCESS_VERSION
        or operator["model_version"] != MISSION_ACCESS_VERSION
        or operator["model"] != OST_GEOMAGNETIC_PENETRATION_MODEL
        or meta["penetration_model"] != operator["model"]
        or meta["time_multiplier"] != "none"
        or meta["kp"] != "3"
        or meta["particle"] != "proton"
        or operator["parameters"] != trace
        or meta["source_statistic_application"]
        != (
            "source_peak_not_instantaneous_orbit_maximum"
            if peak
            else "mission_fluence_no_time_rescaling"
        )
    ):
        raise ValueError("Different SEP orbit operator or temporal basis.")
    return product


def load_rows(folder: Path = erb.OUTPUTS, *, guards_sha: str = GUARDS_SHA) -> list[Row]:
    """Keep 2/4 for refined source energies and 1 for a single native ERB grid."""
    data = saved._read_report(
        folder / "validation" / GUARDS_FILE,
        guards_sha,
        saved.MAX_COMPRESSED_BYTES,
        saved.MAX_DECODED_BYTES,
    )
    # Checks input digests, mission configuration, levels and both orbit policies.
    rows = gcr._extract(data, True, matrix._pins())
    for case in data["scenarios"]:
        previous = None
        for lv in case["levels"][1:]:
            level = lv["level"]
            products = []
            for mode in AssessmentMode:
                (entry,) = (r for r in lv["on_orbit_sources"] if r["key"] == f"sep:{mode.value}:1")
                product = _sep(entry, mode, level, lv["orbit_operators"]["sep"])
                products.append(product)
                s = product.spectrum
                rows.append(
                    dict(
                        source="sep",
                        orbit=case["scenario"],
                        mode=mode.value,
                        level=level,
                        x=s.x,
                        y=s.y,
                        nodes=len(s.x),
                        xy_sha256=digest((s.x, s.y)),
                        incident_unit=s.y_unit.value,
                        time_factor="none",
                    )
                )
            if previous is not None:
                matrix.nesting_check(previous, tuple(products), orbital=True)
            previous = tuple(products)
    for r in rows:
        r.update(
            ordinate_basis="point_sample",
            edges_mev=None,
            version=OST_GCR_SOURCE_VERSION if r["source"] == "gcr" else VERSIONS["sep"],
            provenance=dict(
                matrix_sha256=guards_sha,
                access=MISSION_ACCESS_VERSION,
                mission_seconds=157788000,
                status="INCOMPLETE",
            ),
        )
    rows.extend(erb.load_rows(folder))
    expected = {
        (src, orbit, mode, n)
        for src in ("gcr", "sep", "ap8", "ap9")
        for orbit in erb.ORBITS
        for mode in erb.PRODUCTS
        for n in ((2, 4) if src in ("gcr", "sep") else (1,))
    }
    if (
        len(rows) != len(expected)
        or {(r["source"], r["orbit"], r["mode"], r["level"]) for r in rows} != expected
    ):
        raise ValueError("Missing or repeated Stage 4.5 proton source.")
    return rows
