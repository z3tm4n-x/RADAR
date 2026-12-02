"""Portable independent audit of an authenticated three-orbit proton replay.

Only saved JSON/gzip artifacts are read. No ignored Python script, transport,
source model, orbit operator or production integrator is imported. Source
weights and the fold are reconstructed independently with math.fsum. Numerical
zeros in the represented component do not prove a missing physical tail zero.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from decimal import Decimal, localcontext
import gzip
from hashlib import sha256
import json
from math import fsum, isfinite, ulp
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radar.validation.report_io import write_new_json_report  # noqa: E402

Json = dict[str, Any]
MATRIX_SHA = "95a5bf73f5e80d440eac8b1cd1a67d05f61ddae11aa6e43aac22d953482f1173"
GEO_SHA = "87b3c592f29ee4f5f50537e4b6cf8aad4b044f1516bc92ed19da0a085ede8c0e"
CACHE_AUDIT_SHA = "1f923ca5ebbfc331f00a34abc2c6785e70e806ec7642ea33c036384e457bc56c"
CONTEXT_SHA = "10cc9fd38cedaa4520dfdc776e2fdc57c665d6ee1614171e02c56537816b6d4c"
REQUEST_SHA = "e3b065127094d6a0854b14b3ef6122c14864859d78fd4afcbf67f43156cad115"
ORDER = tuple(
    (orbit, level, mode)
    for orbit in ("GEO", "LEO", "HEO")
    for level in (1, 2, 4)
    for mode in ("peak", "cumulative")
)
NODES = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
WEIGHTS = (0.34785484513745385, 0.6521451548625461, 0.6521451548625461, 0.34785484513745385)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def canonical_pin_map(pins: Json) -> dict[str, str]:
    """Normalize historical Windows separators without reading old script paths."""
    result: dict[str, str] = {}
    for name, pin in pins.items():
        canonical_name = name.replace("\\", "/")
        require(canonical_name not in result, "Duplicate normalized input pin path")
        require(
            isinstance(pin, str)
            and len(pin) == 64
            and all(character in "0123456789abcdef" for character in pin),
            "Invalid input pin",
        )
        result[canonical_name] = pin
    return result


def _unique_pairs(pairs: list[tuple[str, Any]]) -> Json:
    result: Json = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(value: str) -> Any:
    raise ValueError(f"Non-finite JSON value: {value}")


def read_pinned(path: Path, pin: str, *, compressed: bool = False) -> Json:
    require(digest(path) == pin, f"Input SHA256 mismatch: {path}")
    if compressed:
        require(path.stat().st_size <= 64 * 1024 * 1024, "Compressed source exceeds 64 MiB")
        with gzip.open(path, "rb") as stream:
            payload = stream.read(512 * 1024 * 1024 + 1)
        require(len(payload) <= 512 * 1024 * 1024, "Decoded source exceeds 512 MiB")
    else:
        payload = path.read_bytes()
    value = json.loads(payload, object_pairs_hook=_unique_pairs, parse_constant=_nonfinite)
    require(isinstance(value, dict), "A JSON object is required")
    return cast(Json, value)


def point_value(source: Json, energy: float) -> float:
    x, y = source["x"], source["y"]
    require(x[0] <= energy <= x[-1], "Source extrapolation is forbidden")
    i = min(bisect_right(x, energy) - 1, len(x) - 2)
    fraction = (energy - x[i]) / (x[i + 1] - x[i])
    return float((1 - fraction) * y[i] + fraction * y[i + 1])


def panel_samples(lower: float, upper: float) -> tuple[tuple[float, float, float], ...]:
    require(isfinite(lower) and isfinite(upper) and 0 < lower < upper, "Invalid source panel")
    return tuple(
        (
            lower + 0.5 * (1 + node) * (upper - lower),
            0.5 * (1 + node),
            0.5 * weight * (upper - lower),
        )
        for node, weight in zip(NODES, WEIGHTS, strict=True)
    )


def fold_source_from_cache(
    source: Json, panels: list[Json], responses: dict[float, tuple[float, ...]]
) -> tuple[float, ...]:
    """Independent original-order GL4 contributions, accurately summed per bin.

    Evaluate F in normalized panel coordinates, NOT F(rounded response E).
    Unknown/unsupported panels are excluded only as explicitly recorded by the
    authenticated operator; their source mass is independently retained below.
    """
    require(bool(responses), "A complete nonempty response cache is required")
    bins = len(next(iter(responses.values())))
    contributions: list[list[float]] = [[] for _ in range(bins)]
    for panel in panels:
        kind = panel["classification"]
        require(
            kind in ("evaluate", "omitted_unsupported", "source_zero"),
            "Unknown panel classification",
        )
        if kind != "evaluate":
            continue
        lower, upper = panel["lower_mev"], panel["upper_mev"]
        left, right = point_value(source, lower), point_value(source, upper)
        for energy, fraction, weight in panel_samples(lower, upper):
            require(energy in responses, "Missing response must never be treated as zero")
            counts = responses[energy]
            require(len(counts) == bins, "Response bin count changed")
            source_weight = weight * ((1 - fraction) * left + fraction * right)
            for index, value in enumerate(counts):
                require(
                    type(value) in (float, int) and isfinite(value) and value >= 0,
                    "Invalid response count",
                )
                contributions[index].append(source_weight * value)
    return tuple(fsum(values) for values in contributions)


def check_source_contract(source: Json, mode: str) -> None:
    require(mode in ("peak", "cumulative"), "Unknown temporal mode")
    peak = mode == "peak"
    expected = {
        "source": "gcr",
        "particle": "proton",
        "location": "on_orbit",
        "shielding": None,
        "assessment_mode": mode,
        "x_unit": "MeV",
        "axis_kind": "kinetic_energy",
        "ordinate_basis": "point_sample",
        "bin_edges": None,
        "angular_basis": "omnidirectional_4pi",
        "y_unit": "cm^-2 s^-1 MeV^-1" if peak else "cm^-2 MeV^-1",
        "quantity": "maximum_differential_flux" if peak else "differential_fluence",
        "temporal_basis": "source_maximum" if peak else "mission_total",
        "mission_duration_s": None if peak else 157788000.0,
        "completeness": "incomplete",
    }
    require(
        all(source.get(k) == v for k, v in expected.items()),
        "Source physical/time/unit contract changed",
    )
    require(bool(source["incomplete_reasons"]), "Inherited source warnings must remain")
    require(len(source["x"]) == len(source["y"]) >= 2, "Malformed source arrays")
    require(
        all(type(v) in (float, int) and isfinite(v) and v > 0 for v in source["x"]),
        "Invalid source energy",
    )
    require(
        all(a < b for a, b in zip(source["x"], source["x"][1:])),
        "Source energies must increase strictly",
    )
    require(
        all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in source["y"]),
        "Invalid source ordinate",
    )


def scalar_comparison(previous: float, refined: float, source_integral: float) -> Json:
    require(
        all(
            type(v) in (float, int) and isfinite(v) and v >= 0
            for v in (previous, refined, source_integral)
        ),
        "Invalid comparison value",
    )
    difference = abs(refined - previous)
    relative = difference / previous if previous > 0 else None
    status = (
        "positive_to_zero"
        if previous > 0 == refined
        else "zero_to_positive"
        if previous == 0 < refined
        else "both_zero"
        if previous == refined == 0
        else "positive_reference"
    )
    return {
        "previous_value": previous,
        "refined_value": refined,
        "signed_difference": refined - previous,
        "absolute_relative_to_previous_positive": relative,
        "absolute_relative_to_previous_input": difference / source_integral
        if source_integral > 0
        else None,
        "strictly_below_one_percent": relative < 0.01 if relative is not None else None,
        "zero_status": status,
    }


def compare_bin_masses(
    previous: tuple[float, ...], refined: tuple[float, ...], source_integral: float
) -> Json:
    require(len(previous) == len(refined) > 0, "Bin alignment required")
    require(
        all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in (*previous, *refined)),
        "Invalid bin mass",
    )
    left, right = fsum(previous), fsum(refined)
    absolute_l1 = fsum(abs(b - a) for a, b in zip(previous, refined, strict=True))
    relative_l1 = absolute_l1 / left if left > 0 else None
    positive = tuple(abs(b - a) / a for a, b in zip(previous, refined, strict=True) if a > 0)
    return {
        "integral": scalar_comparison(left, right, source_integral),
        "l1_bin_mass_difference": absolute_l1,
        "l1_relative_to_previous_positive_integral": relative_l1,
        "l1_relative_to_previous_input": absolute_l1 / source_integral
        if source_integral > 0
        else None,
        "l1_strictly_below_one_percent": relative_l1 < 0.01 if relative_l1 is not None else None,
        "positive_reference_bin_count": len(positive),
        "maximum_positive_reference_bin_relative_difference": max(positive) if positive else None,
        "both_zero_bin_count": sum(a == b == 0 for a, b in zip(previous, refined, strict=True)),
        "zero_to_positive_bin_count": sum(
            a == 0 < b for a, b in zip(previous, refined, strict=True)
        ),
        "positive_to_zero_bin_count": sum(
            a > 0 == b for a, b in zip(previous, refined, strict=True)
        ),
        "normalization": "previous_positive_represented_bin_integral_not_physical_total",
    }


def _near(actual: float, expected: float, label: str) -> float:
    require(isfinite(actual) and isfinite(expected), f"Non-finite {label}")
    require((actual == 0) == (expected == 0), f"Zero transition in independent {label}")
    error_ulp = abs(actual - expected) / max(ulp(actual), ulp(expected))
    require(error_ulp <= 32, f"Independent {label} differs by {error_ulp} ULP")
    return error_ulp


def check_completed_replay(report: Json) -> None:
    orchestration = report["orchestration"]
    require(
        orchestration["complete"] is True and orchestration["transport_performed"] is False,
        "Replay did not complete without transport",
    )
    elapsed, hard = orchestration["elapsed_whole_job_seconds"], orchestration["hard_wall_seconds"]
    require(
        type(elapsed) in (float, int)
        and type(hard) in (float, int)
        and isfinite(elapsed)
        and isfinite(hard)
        and 0 <= elapsed <= hard == 450.0,
        "Replay whole-job budget not satisfied",
    )
    require(
        report["options"]
        == {
            "depth_partition_strategy": "per_output_bin_active_cells",
            "subdivisions": 1,
            "max_response_evaluations": 1916,
            "max_bin_response_evaluations": 155196,
            "max_depth_samples": 52277232,
        },
        "Replay algorithm/budgets changed",
    )


def extract_sources(matrix: Json) -> dict[tuple[str, int, str], Json]:
    require(matrix["schema_version"] == "radar.stage4.source-grid-matrix.v1", "Wrong source schema")
    require(
        matrix["gcr_lag_boundary_grid"] is True and matrix["status"] == "INCOMPLETE",
        "Wrong source policy",
    )
    require(
        matrix["source_measure"] == "piecewise_linear_point_density_on_declared_finite_interval",
        "Wrong source measure",
    )
    for flag in (
        "normative_export_allowed",
        "physical_accuracy_verified",
        "stage4_complete",
        "production_defaults_changed",
        "proton_transport_convergence_verified",
        "orbit_sampling_convergence_verified",
    ):
        require(matrix[flag] is False, f"Unexpected source qualification: {flag}")
    result: dict[tuple[str, int, str], Json] = {}
    expected_orbits = {
        "GEO": (35786.0, 35786.0, 0.0),
        "LEO": (400.0, 400.0, 51.6),
        "HEO": (39700.0, 500.0, 63.4),
    }
    scenarios = matrix["scenarios"]
    require(
        len(scenarios) == 3 and {s["scenario"] for s in scenarios} == set(expected_orbits),
        "Wrong orbit roster",
    )
    for scenario in scenarios:
        orbit, config = scenario["scenario"], scenario["config"]
        require(
            (
                config["orbit"]["apogee_altitude_km"],
                config["orbit"]["perigee_altitude_km"],
                config["orbit"]["inclination_deg"],
            )
            == expected_orbits[orbit],
            "Orbit parameters changed",
        )
        require(
            config["kp"] == 3
            and config["mission"]["launch_year"] == 2026
            and config["mission"]["lifetime_years"] == 5
            and config["mission"]["solar_activity_level"] == "mean"
            and config["methodology"]["profile"] == "ost_134_1044_2007",
            "Mission/profile changed",
        )
        require(
            [row["level"] for row in scenario["levels"]] == [1, 2, 4], "Wrong refinement levels"
        )
        for row in scenario["levels"]:
            for mode in ("peak", "cumulative"):
                selected = [s for s in row["on_orbit_sources"] if s["key"] == f"gcr:{mode}:1"]
                require(len(selected) == 1, "Missing or duplicate original proton source")
                source = selected[0]["product"]["spectrum"]
                check_source_contract(source, mode)
                key = (orbit, row["level"], mode)
                require(key not in result, "Duplicate source key")
                result[key] = source
    require(set(result) == set(ORDER), "Incomplete original source roster")
    return result


def load_cache(
    job: Path, certificate: Json
) -> tuple[dict[float, tuple[float, ...]], Json, list[list[Any]]]:
    context = json.loads(
        (job / "context.json").read_bytes(),
        object_pairs_hook=_unique_pairs,
        parse_constant=_nonfinite,
    )
    require(sha256(canonical(context)).hexdigest() == CONTEXT_SHA, "Historical context changed")
    require(
        certificate["verification_passed"] is True
        and certificate["context_sha256"] == CONTEXT_SHA
        and certificate["checkpoint_count"] == 1916,
        "Wrong authenticated prior cache audit",
    )
    paths = sorted((job / "checkpoints").glob("*.json"))
    require(
        {p.name for p in paths} == {f"response_{i:04d}.json" for i in range(1916)},
        "Incomplete or foreign cache files",
    )
    responses: dict[float, tuple[float, ...]] = {}
    manifest: list[list[Any]] = []
    scalar_calls = 0
    depth_samples = 0
    for index, path in enumerate(paths):
        require(0 < path.stat().st_size <= 32768, "Oversize/empty cache record")
        record = json.loads(
            path.read_bytes(), object_pairs_hook=_unique_pairs, parse_constant=_nonfinite
        )
        require(
            record["complete"] is True
            and record["context_sha256"] == CONTEXT_SHA
            and record["response_index"] == index,
            "Incomplete/misbound cache record",
        )
        require(
            record["schema"] == "radar.local.complete-bin-depth-response.v1",
            "Wrong response schema",
        )
        body = {k: v for k, v in record.items() if k != "payload_sha256"}
        require(
            sha256(canonical(body)).hexdigest() == record["payload_sha256"],
            "Response payload changed",
        )
        energy, values = record["energy_mev"], tuple(record["response"]["counts"])
        require(
            record["energy_hex"] == float(energy).hex() and energy not in responses,
            "Duplicate/wrong exact response energy",
        )
        require(
            len(values) == 81
            and all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in values),
            "Invalid complete response counts",
        )
        require(
            record["primitive_calls_completed"] == 81
            and record["work"]["budget_exceeded_count"] == 0
            and record["work"]["pdf_support_missing"] is False,
            "Incomplete response work",
        )
        require(
            record["work"]["scalar_response_count"] == 81
            and len(record["work"]["bin_gl4_samples"]) == 81
            and all(type(v) is int and v >= 0 for v in record["work"]["bin_gl4_samples"])
            and sum(record["work"]["bin_gl4_samples"]) == record["work"]["total_gl4_samples"],
            "Invalid primitive work ledger",
        )
        scalar_calls += record["primitive_calls_completed"]
        depth_samples += record["work"]["total_gl4_samples"]
        responses[energy] = values
        manifest.append([path.name, path.stat().st_size, digest(path), record["payload_sha256"]])
    require(
        sha256(canonical(manifest)).hexdigest() == certificate["checkpoint_file_manifest_sha256"],
        "Cache differs from independently audited complete inventory",
    )
    require(
        scalar_calls == certificate["primitive_scalar_calls"] == 155196
        and depth_samples == certificate["planned_depth_gl4_samples"] == 52277232,
        "Historical complete work inventory differs",
    )
    return responses, context, manifest


def audit(args: argparse.Namespace) -> Json:
    started = perf_counter()
    report = read_pinned(args.report, args.report_sha256)
    baseline = read_pinned(args.geo_reference, args.geo_sha256)
    certificate = read_pinned(args.cache_audit, args.cache_audit_sha256)
    matrix = read_pinned(args.source_matrix, args.source_matrix_sha256, compressed=True)
    sources = extract_sources(matrix)
    del matrix
    responses, context, manifest = load_cache(args.cache_job, certificate)
    require(
        report["schema"] == "radar.stage4.three-orbit-cached-secondary.v1"
        and report["status"] == "INCOMPLETE",
        "Wrong replay result schema",
    )
    check_completed_replay(report)
    require(
        report["original_context_sha256"] == CONTEXT_SHA
        and canonical(report["original_context"]) == canonical(context),
        "Replay context changed",
    )
    require(report["original_geo_report_sha256"] == args.geo_sha256, "Wrong GEO reference")
    require(
        report["input_pins_before"] == report["input_pins_after"]
        and report["all_pins_unchanged"] is True,
        "Producer observed an input change",
    )
    producer_pins = canonical_pin_map(report["input_pins_before"])
    historical_pins = canonical_pin_map(context["pins"])
    require(
        len(producer_pins) == 2121
        and len(historical_pins) == 201
        and all(producer_pins.get(name) == pin for name, pin in historical_pins.items()),
        "Historical physics/context pins were not preserved",
    )
    for name, _size, pin, _payload in manifest:
        matching = [
            value for key, value in producer_pins.items() if key.endswith("/checkpoints/" + name)
        ]
        require(matching == [pin], "Producer did not pin the exact complete cache inventory")
    for flag in (
        "normative_export_allowed",
        "physical_accuracy_verified",
        "depth_quadrature_convergence_verified",
        "production_defaults_changed",
        "source_grids_remapped",
        "implicit_time_factor_applied",
        "stage4_complete",
    ):
        require(report[flag] is False, f"Unsupported qualification: {flag}")
    require(
        report["source_order"] == [list(key) for key in ORDER] and len(report["cases"]) == 18,
        "Wrong output roster",
    )
    require(
        report["controls"] == context["controls"]
        and report["comparison_window"] == context["comparison_window_mev"],
        "Output geometry changed",
    )
    replay = report["replay"]
    require(
        replay["complete_cache_records"] == replay["response_requests"] == 1916
        and replay["request_order_sha256"] == REQUEST_SHA
        and replay["source_accumulation_order_unchanged"] is True,
        "Wrong response reuse roster/order",
    )
    require(
        replay["physical_K_calls"]
        == replay["new_scalar_responses_calculated"]
        == replay["new_gl4_depth_samples_calculated"]
        == 0,
        "Replay unexpectedly recomputed transport",
    )
    require(
        replay["cached_scalar_responses_represented"] == 155196
        and replay["cached_gl4_depth_samples_represented"] == 52277232,
        "Reused work inventory differs from authenticated cache",
    )
    diag, old_diag = report["diagnostics"], baseline["diagnostics"]
    panels = old_diag["panel_records"]
    require(
        diag["panel_records"] == panels
        and diag["common_incomplete_reasons"] == old_diag["common_incomplete_reasons"],
        "Integration partition or common unknown warnings changed",
    )
    require(
        diag["source_count"] == 18 and len(diag["source_integrals_by_source"]) == 18,
        "Wrong source-ledger count",
    )
    require(
        diag["unresolved_response_resolution_panels"] == 100
        and diag["omitted_unsupported_intervals"] == 380,
        "Resolution/UNKNOWN ledger changed",
    )
    require(
        diag["depth_fallback_bin_response_count"] == 0
        and diag["depth_active_pdf_support_missing"] is False,
        "Incomplete reused partitions",
    )
    requested = list(
        dict.fromkeys(
            e
            for p in panels
            if p["classification"] == "evaluate"
            for e, _, _ in panel_samples(p["lower_mev"], p["upper_mev"])
        )
    )
    require(
        len(requested) == 1916
        and set(requested) == set(responses)
        and sha256(canonical(requested)).hexdigest() == REQUEST_SHA,
        "Independent quadrature requires a different cache/order",
    )
    edges, centers, window = (
        context["controls"]["output_edges_mev"],
        context["controls"]["output_centers_mev"],
        report["comparison_window"],
    )
    full_widths = [b - a for a, b in zip(edges, edges[1:])]
    widths = [max(0.0, min(b, window[1]) - max(a, window[0])) for a, b in zip(edges, edges[1:])]
    require(edges[0] <= window[0] < window[1] <= edges[-1], "Common window not covered")
    summaries, masses, source_totals = [], {}, {}
    maximum_fold_ulp = 0.0
    with localcontext() as decimal_context:
        decimal_context.prec = 70
        for index, (case, key) in enumerate(zip(report["cases"], ORDER, strict=True)):
            orbit, level, mode = key
            require(
                (case["orbit"], case["source_level"], case["mode"]) == key, "Case order changed"
            )
            source, spectrum = case["source"], case["spectrum"]
            require(
                canonical(source) == canonical(sources[key]),
                "Source differs from authenticated original matrix",
            )
            require(
                source["x"] == sources["GEO", level, mode]["x"]
                and len(source["x"]) == {1: 369, 2: 449, 4: 609}[level],
                "Original energy/guard nodes changed",
            )
            require(case["source_nodes"] == len(source["x"]), "Wrong source node count")
            check_source_contract(source, mode)
            require(
                spectrum["x"] == centers
                and spectrum["bin_edges"] == edges
                and spectrum["ordinate_basis"] == "bin_average"
                and spectrum["completeness"] == "incomplete"
                and spectrum["location"] == "behind_shield"
                and spectrum["axis_kind"] == "kinetic_energy",
                "Protected bin contract changed",
            )
            require(
                spectrum["shielding"]
                == {
                    "material": "aluminium",
                    "areal_density_g_cm2": 0.1,
                    "areal_density_unit": "g/cm^2",
                },
                "Shield changed",
            )
            require(
                spectrum["transformation_chain"][:-1] == source["transformation_chain"],
                "Source history changed",
            )
            require(
                set(source["incomplete_reasons"]) | set(diag["common_incomplete_reasons"])
                == set(spectrum["incomplete_reasons"]),
                "Missing/extra warning reasons",
            )
            for field in (
                "assessment_mode",
                "quantity",
                "x_unit",
                "y_unit",
                "temporal_basis",
                "mission_duration_s",
                "angular_basis",
                "particle",
                "source",
                "species",
            ):
                require(spectrum[field] == source[field], f"Changed output semantics: {field}")
            if orbit == "GEO":
                require(
                    canonical(spectrum) == canonical(baseline["cases"][index]["spectrum"]),
                    "GEO output is not exactly preserved",
                )
            folded = fold_source_from_cache(source, panels, responses)
            for count, width, density in zip(folded, full_widths, spectrum["y"], strict=True):
                maximum_fold_ulp = max(
                    maximum_fold_ulp, _near(count / width, density, "source-weighted bin density")
                )
            original_integral = fsum(
                (b - a) * (0.5 * ya + 0.5 * yb)
                for a, b, ya, yb in zip(source["x"], source["x"][1:], source["y"], source["y"][1:])
            )
            require(
                case["input_piecewise_linear_integral"] == original_integral,
                "Original point-source integral changed",
            )
            decimal_source = sum(
                (Decimal.from_float(b) - Decimal.from_float(a))
                * (Decimal.from_float(ya) + Decimal.from_float(yb))
                / 2
                for a, b, ya, yb in zip(source["x"], source["x"][1:], source["y"], source["y"][1:])
            )
            _near(original_integral, float(decimal_source), "original source integral")
            ledger = diag["source_integrals_by_source"][index]
            require(
                ledger["source_index"] == index
                and ledger["source_node_count"] == len(source["x"])
                and ledger["assessment_mode"] == mode
                and ledger["source_weight_is_not_missing_output_bound"] is True,
                "Wrong source ledger identity",
            )
            by_class = {
                category: fsum(
                    (p["upper_mev"] - p["lower_mev"])
                    * (
                        0.5 * point_value(source, p["lower_mev"])
                        + 0.5 * point_value(source, p["upper_mev"])
                    )
                    for p in panels
                    if p["classification"] == category
                )
                for category in ("evaluate", "omitted_unsupported", "source_zero")
            }
            require(
                ledger["total_point_source_integral"] == original_integral
                and ledger["evaluated_point_source_integral"] == by_class["evaluate"]
                and ledger["omitted_unknown_point_source_integral"]
                == by_class["omitted_unsupported"]
                and ledger["source_zero_point_source_integral"] == by_class["source_zero"]
                and ledger["partition_point_source_integral"] == fsum(by_class.values()),
                "Wrong source coverage/mass ledger",
            )
            trace = dict(spectrum["transformation_chain"][-1]["parameters"])
            require(
                json.loads(trace["source_integrals"]) == ledger
                and trace["source_grid_remapped"]
                == trace["implicit_time_factor_applied"]
                == "false",
                "Wrong source trace/time factor",
            )
            mass = tuple(y * w for y, w in zip(spectrum["y"], widths, strict=True))
            integral = fsum(mass)
            metrics = case["metrics"]
            require(
                metrics["covered_window_integral"] == metrics["integrated_window_value"] == integral
                and metrics["fully_covered"] is True
                and metrics["uncovered_width_mev"] == 0.0,
                "Wrong covered-window integral",
            )
            require(
                metrics["integral_unit"] == ("cm^-2 s^-1" if mode == "peak" else "cm^-2")
                and metrics["unknown_tail_bound_available"] is False,
                "Wrong integrated unit/tail claim",
            )
            decimal_area = sum(
                Decimal.from_float(y) * Decimal.from_float(w)
                for y, w in zip(spectrum["y"], widths, strict=True)
            )
            _near(integral, float(decimal_area), "protected integral")
            masses[key], source_totals[key] = mass, original_integral
            summaries.append(
                {
                    "orbit": orbit,
                    "source_level": level,
                    "mode": mode,
                    "represented_integral": integral,
                    "integral_unit": metrics["integral_unit"],
                    "source_integral": original_integral,
                    "evaluated_source_mass": by_class["evaluate"],
                    "omitted_unknown_source_mass": by_class["omitted_unsupported"],
                    "incomplete_reason_count": len(spectrum["incomplete_reasons"]),
                    "represented_component_all_zero": not any(mass),
                    "zero_component_with_positive_unknown_source": not any(mass)
                    and by_class["omitted_unsupported"] > 0,
                    "missing_physical_contribution_is_zero": False,
                }
            )
    comparisons = []
    for orbit in ("GEO", "LEO", "HEO"):
        for mode in ("peak", "cumulative"):
            for left, right in ((1, 2), (2, 4)):
                a, b = (orbit, left, mode), (orbit, right, mode)
                comparisons.append(
                    {
                        "orbit": orbit,
                        "mode": mode,
                        "source_levels": [left, right],
                        "source_integral": scalar_comparison(
                            source_totals[a], source_totals[b], source_totals[a]
                        ),
                        **compare_bin_masses(masses[a], masses[b], source_totals[a]),
                    }
                )
    require(
        report["source_comparisons"] == comparisons, "Independent source-grid comparisons disagree"
    )
    criteria = [
        {
            "orbit": row["orbit"],
            "mode": row["mode"],
            "source_levels": [2, 4],
            "relative_integral_change": row["integral"]["absolute_relative_to_previous_positive"],
            "strict_one_percent_positive_integral_pass": row["integral"][
                "strictly_below_one_percent"
            ],
            "zero_status": row["integral"]["zero_status"],
            "shape_metrics_are_diagnostics_not_tail_accuracy_proof": True,
        }
        for row in comparisons
        if row["source_levels"] == [2, 4]
    ]
    for path, pin in (
        (args.report, args.report_sha256),
        (args.geo_reference, args.geo_sha256),
        (args.source_matrix, args.source_matrix_sha256),
        (args.cache_audit, args.cache_audit_sha256),
    ):
        require(digest(path) == pin, "Input changed during independent audit")
    require(
        all(
            digest(args.cache_job / "checkpoints" / name) == pin
            for name, _size, pin, _payload in manifest
        ),
        "Checkpoint changed during audit",
    )
    return {
        "schema": "radar.validation.three-orbit-replay-independent.v1",
        "verification_passed": True,
        "status": "INCOMPLETE",
        "report_sha256": args.report_sha256,
        "source_matrix_sha256": args.source_matrix_sha256,
        "geo_reference_sha256": args.geo_sha256,
        "historical_cache_audit_sha256": args.cache_audit_sha256,
        "historical_context_sha256": CONTEXT_SHA,
        "historical_201_live_pin_check_repeated_here": False,
        "producer_pin_map_entries": 2121,
        "historical_context_pin_values_preserved": 201,
        "checkpoint_file_pins_independently_rechecked": 1916,
        "cached_scalar_calls": 155196,
        "cached_planned_depth_gl4_samples": 52277232,
        "portable_audit_uses_only_saved_artifacts_not_old_local_python_scripts": True,
        "source_count": 18,
        "exact_original_source_records": 18,
        "geo_output_records_exact": 6,
        "independent_fold_output_bins": 18 * 81,
        "independent_fold_max_ulp": maximum_fold_ulp,
        "independent_fold_method": "original_normalized_GL4_source_weights_plus_fsum_no_transport",
        "source_panel_count": len(panels),
        "unique_cached_responses": len(responses),
        "source2_to4_registered_criterion": "strictly_less_than_one_percent_relative_to_positive_represented_integral",
        "registered_positive_integral_criterion_all_six_pass": all(
            row["strict_one_percent_positive_integral_pass"] is True for row in criteria
        ),
        "both_zero_is_convergence_pass": False,
        "case_summaries": summaries,
        "comparisons": comparisons,
        "source2_to4_criteria": criteria,
        "new_K_evaluations": 0,
        "new_source_orbit_evaluations": 0,
        "new_LEO_HEO_vs_legacy_depth48_comparison_claimed": False,
        "physical_accuracy_verified": False,
        "full_source_convergence_verified": False,
        "normative_export_allowed": False,
        "script_sha256": digest(Path(__file__)),
        "elapsed_s": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--source-matrix", type=Path, required=True)
    parser.add_argument("--source-matrix-sha256", default=MATRIX_SHA)
    parser.add_argument("--geo-reference", type=Path, required=True)
    parser.add_argument("--geo-sha256", default=GEO_SHA)
    parser.add_argument("--cache-job", type=Path, required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--cache-audit-sha256", default=CACHE_AUDIT_SHA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Verification output must be new")
    result = audit(args)
    write_new_json_report(args.output, result)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": digest(args.output),
                "verification_passed": True,
                "registered_positive_integral_criterion_all_six_pass": result[
                    "registered_positive_integral_criterion_all_six_pass"
                ],
                "normative_export_allowed": False,
                "independent_fold_max_ulp": result["independent_fold_max_ulp"],
                "source2_to4_criteria": result["source2_to4_criteria"],
                "zero_component_with_unknown_source": [
                    c
                    for c in result["case_summaries"]
                    if c["zero_component_with_positive_unknown_source"]
                ],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
