"""Mission-level IRENE percentiles. Do not mix rows, particles or scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from radar.core.project import CalculationConfig
from radar.core.types import AssessmentMode
from radar.erb.irene_mission import KNOTS, _mission_reports

Array = NDArray[np.float64]
DEFAULT_PERCENTILES = (50, 90, 95)


@dataclass(frozen=True)
class _Rank:
    """IRENE 1.58.001 User's Guide, p. 28. Ranks are one-based."""

    low: int
    high: int
    weight: float
    endpoint: str | None

    @classmethod
    def for_percent(cls, percent: int, n: int) -> _Rank:
        # Keep integral ranks exact even at the boundary, e.g. P95 for N=19.
        rank = percent * (n + 1)
        if rank <= 100:
            return cls(1, 1, 0.0, "minimum")
        if rank >= 100 * n:
            return cls(n, n, 0.0, "maximum")
        low, remainder = divmod(rank, 100)
        return cls(low, low + int(remainder != 0), remainder / 100, None)

    def evaluate(self, ordered: Array) -> Array:
        a, b = ordered[self.low - 1], ordered[self.high - 1]
        return np.asarray(a + (b - a) * self.weight, dtype=np.float64)


def _groups(n: int) -> dict[str, tuple[int, int]]:
    """Inclusive, one-based scenario numbers; no resampling or new IRENE calls."""
    if n < 40 or n % 4:
        raise ValueError("IRENE convergence check requires a multiple of 4, at least 40 scenarios.")
    return {
        "quarter": (1, n // 4),
        "first_half": (1, n // 2),
        "second_half": (n // 2 + 1, n),
        "full": (1, n),
    }


def _relative(difference: float, reference: float) -> dict[str, Any]:
    if reference == 0:
        return {
            "percent": None,
            "reason": "both_zero" if difference == 0 else "zero_reference",
        }
    return {"percent": 100.0 * (difference / reference)}


class _Distribution:
    """Collect just enough data for one particle and one depth, in scenario order."""

    def __init__(self, *, peak: bool, grid: dict[str, Any]):
        self.grid = grid
        self.peak = peak
        self.integrals: list[float] = []
        self.times: list[float | None] = []
        self.spectra: dict[str, list[Array]] = {}
        self.reasons: set[str] = set()
        self.depth_budget_exceeded: bool | None = None

    def add(
        self,
        integral: float,
        spectra: dict[str, Any],
        *,
        mjd: float | None = None,
    ) -> None:
        if not np.isfinite(integral) or integral < 0:
            raise ValueError("Invalid IRENE scenario integral.")
        if self.integrals and spectra.keys() != self.spectra.keys():
            raise ValueError("Missing IRENE spectral component.")
        self.integrals.append(integral)
        if self.peak:
            self.times.append(mjd if integral > 0 else None)
        for key, values in spectra.items():
            row = np.asarray(values, dtype=float)
            if (
                row.shape != (len(self.grid["energy_mev"]),)
                or not np.isfinite(row).all()
                or np.any(row < 0)
            ):
                raise ValueError("Invalid IRENE scenario spectrum.")
            self.spectra.setdefault(key, []).append(row)

    def add_layer(self, product: dict[str, Any]) -> None:
        if any(product[key] != value for key, value in self.grid.items()):
            raise ValueError("Inconsistent IRENE output grids or units.")
        self.reasons.update(product["incomplete_reasons"])
        if "depth_budget_exceeded" in product:
            self.depth_budget_exceeded = bool(
                self.depth_budget_exceeded or product["depth_budget_exceeded"]
            )
        if self.peak:
            key = "envelope_per_cm2_s_mev"
            self.add(product["flux_per_cm2_s"], {key: product[key]}, mjd=product["mjd"])
        else:
            keys = (
                ("total", "primary_survived", "secondary") if "secondary" in product else ("total",)
            )
            self.add(product["fluence_per_cm2"], {k: product[k] for k in keys})

    def _stability(
        self, groups: dict[str, tuple[int, int]], ranks: dict[str, dict[str, _Rank]]
    ) -> dict[str, Any]:
        # Compare the total spectrum, not a sum of marginal component percentiles.
        if self.peak:
            key = "envelope_per_cm2_s_mev"
        else:
            key = "total" if "bin_edges_mev" in self.grid else "fluence_per_cm2_mev"
        if "bin_edges_mev" in self.grid:
            weights = np.diff(self.grid["bin_edges_mev"])
        else:
            widths = np.diff(self.grid["energy_mev"])
            weights = 0.5 * (np.r_[0.0, widths] + np.r_[widths, 0.0])

        # The first column holds actual simultaneous maxima (or fluences).
        # Sort it independently of the channels, just as in the main report.
        values = np.column_stack((self.integrals, self.spectra[key]))
        estimates: dict[str, dict[str, Array]] = {}
        for group, (start, stop) in groups.items():
            ordered = np.sort(values[start - 1 : stop], axis=0)
            for label, rank in ranks[group].items():
                estimates.setdefault(label, {})[group] = rank.evaluate(ordered)

        def compare(a: Array, b: Array, reference: Array) -> dict[str, Any]:
            delta = np.abs(a - b)
            return {
                "integral": _relative(float(delta[0]), float(reference[0])),
                "spectrum_l1": _relative(
                    float(delta[1:] @ weights), float(reference[1:] @ weights)
                ),
            }

        result = {}
        for label, v in estimates.items():
            first, second, full = v["first_half"], v["second_half"], v["full"]
            result[label] = {
                "integral_by_group": {k: float(x[0]) for k, x in v.items()},
                "quarter_vs_half": compare(v["quarter"], first, first),
                "half_vs_full": compare(first, full, full),
                "disjoint_halves": compare(first, second, full),
            }
        return {"spectrum_key": key, "percentiles": result}

    def report(self, ranks: dict[str, _Rank]) -> dict[str, Any]:
        band_key = "flux_per_cm2_s" if self.peak else "fluence_per_cm2"
        order = np.argsort(self.integrals, kind="stable")
        bands = np.asarray(self.integrals)[order]
        # Independent order statistics: even neighbouring energies need not
        # have the same ordering as each other or the full-band integral.
        sorted_spectra = {k: np.sort(np.stack(v), axis=0) for k, v in self.spectra.items()}
        result: dict[str, Any] = {
            **self.grid,
            "scenario_" + band_key: self.integrals,
            "percentiles": {
                label: {
                    band_key: float(rank.evaluate(bands)),
                    "integral_bracket_scenarios": [
                        int(order[rank.low - 1]) + 1,
                        int(order[rank.high - 1]) + 1,
                    ],
                    **{k: rank.evaluate(data).tolist() for k, data in sorted_spectra.items()},
                }
                for label, rank in ranks.items()
            },
        }
        if self.peak:
            result["scenario_peak_mjd"] = self.times
        if self.reasons:
            result["incomplete_reasons"] = sorted(self.reasons)
        if self.depth_budget_exceeded is not None:
            result["depth_budget_exceeded"] = self.depth_budget_exceeded
        return result


def ensemble_report(
    config: CalculationConfig,
    count: int,
    *,
    percentiles: tuple[int, ...] = DEFAULT_PERCENTILES,
    sample_turns: int | None = None,
    include_shielding: bool = True,
    workers: int | None = 1,
    check_convergence: bool = False,
    control_turns: int | None = None,
) -> dict[str, Any]:
    """Aggregate 1..count. Optional checks quantify sample sensitivity, not accuracy."""
    if type(count) is not int or not 10 <= count <= 999:
        raise ValueError("IRENE ensemble requires 10..999 scenarios (40 recommended).")
    if (
        not percentiles
        or any(type(p) is not int or not 0 <= p <= 100 for p in percentiles)
        or len(set(percentiles)) != len(percentiles)
    ):
        raise ValueError("Specify distinct integer IRENE percentiles in 0..100.")
    ranks = {f"P{p}": _Rank.for_percent(p, count) for p in percentiles}
    if control_turns is not None and not check_convergence:
        raise ValueError("A control window is only available for the IRENE convergence check.")
    groups = _groups(count) if check_convergence else {}
    group_ranks = {
        group: {f"P{p}": _Rank.for_percent(p, stop - start + 1) for p in percentiles}
        for group, (start, stop) in groups.items()
    }

    def summarize(data: _Distribution) -> dict[str, Any]:
        summary = data.report(ranks)
        if groups:
            summary["stability"] = data._stability(groups, group_ranks)
        return summary

    peak = config.assessment_mode is AssessmentMode.PEAK
    depths = config.shielding.thicknesses_g_cm2 if include_shielding else ()
    incident = {s: _Distribution(peak=peak, grid={"energy_mev": x}) for s, x in KNOTS.items()}
    shielded: dict[tuple[float, str], _Distribution] = {}
    members = []
    reports = _mission_reports(
        config,
        1,
        count,
        sample_turns=sample_turns,
        include_shielding=include_shielding,
        workers=workers,
        control_turns=control_turns,
    )
    for n, report in zip(range(1, count + 1), reports, strict=True):
        if report["scenario"] != n:
            raise ValueError("Missing or repeated scenario in IRENE ensemble.")
        members.append(
            {k: report[k] for k in ("scenario", "diagnostics", "sha256_of_flux_file_digests")}
        )
        for s, x in KNOTS.items():
            if peak:
                key = "envelope_per_cm2_s_mev"
                row = report["max_simultaneous_full_band"][s]
                incident[s].add(row["flux_per_cm2_s"], {key: report[key][s]}, mjd=row["mjd"])
            else:
                key = "fluence_per_cm2_mev"
                y = np.asarray(report[key][s])
                band = float((0.5 * (y[1:] + y[:-1])) @ np.diff(x))
                incident[s].add(band, {key: y})
        if include_shielding:
            for d, layer in zip(depths, report["shielding"]["layers"], strict=True):
                if d != layer["al_g_cm2"]:
                    raise ValueError("Inconsistent IRENE aluminium depths.")
                for s in KNOTS:
                    product = layer[s]
                    if n == 1:
                        keys = ("energy_mev", "bin_edges_mev", "bin_average_unit")
                        shielded[d, s] = _Distribution(
                            peak=peak, grid={k: product[k] for k in keys}
                        )
                    shielded[d, s].add_layer(product)

    shared = (
        "status",
        "version",
        "mode",
        "epoch_mjd",
        "duration_s",
        "samples",
        "orbit",
        "time_sampling",
        "cells_per_turn",
        "complete_turns",
        "project_lifetime_years",
        "quadrature_weight_sum_s",
        "convergence",
        "sobol_seed",
        "sampled_turns_zero_based",
    )
    interval = "control window" if control_turns is not None else "mission"
    result: dict[str, Any] = {
        **{k: report[k] for k in shared if k in report},
        "scope": "ERB ensemble; engineering only",
        "includes_shielding": include_shielding,
        "scenario_count": count,
        "members": members,
        "method": "IRENE 1.58.001 User's Guide p.28: clip((N+1)*p,1,N); linear interpolation",
        "ranks": {label: vars(rank) for label, rank in ranks.items()},
        "aggregation": "marginal by particle, depth and quantity; never integrate channel percentiles to obtain a band percentile",
        "statistic": f"{interval} maximum of simultaneous full-band flux and separate channel maxima"
        if peak
        else f"{interval} fluence; spectral component percentiles are not additive",
        "incident": {s: summarize(data) for s, data in incident.items()},
    }
    if groups:
        result["ensemble_stability"] = {
            "scenario_ranges_inclusive": groups,
            "ranks": {
                g: {k: vars(rank) for k, rank in levels.items()}
                for g, levels in group_ranks.items()
            },
            "definition": (
                "Absolute differences as percent of larger sample estimate; "
                "disjoint halves relative to pooled estimate. Discrete spectral L1 "
                "with trapezoidal node weights or bin widths. Not an accuracy bound."
            ),
        }
    if control_turns is not None:
        result["scope"] = "ERB ensemble; engineering control window only, not a mission estimate"
    if include_shielding:
        shield = report["shielding"]
        result["shielding"] = {
            **{k: shield[k] for k in ("geometry", "AP9_transport", "AE9_transport")},
            "layers": [
                {"al_g_cm2": d, **{s: summarize(shielded[d, s]) for s in KNOTS}} for d in depths
            ],
        }
    return result
