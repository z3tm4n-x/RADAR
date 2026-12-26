"""Offline solar inputs for the two GOST R source models, separate from OST G.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from typing import Literal

from radar.solar_activity.model import absolute_month_index, calendar_month_from_absolute_index

GOST_WOLF_FALLBACK = (
    "GOST requires smoothed monthly Wolf numbers; repeated annual OST G.1 "
    "is a diagnostic proxy, not observations or a GOST 25645.302 forecast"
)
GOST_WOLF_UNVERIFIED = "External GOST Wolf series: source and smoothing not independently qualified"
GOST_WOLF_PROXY_METADATA = (
    ("gost_wolf_source", "diagnostic_ost_g1_annual_step"),
    ("gost_wolf_version", "1.0"),
    ("gost_wolf_smoothing", "no_13_month_series"),
    ("gost_wolf_forecast", "no_quarterly_forecast"),
)


@dataclass(frozen=True)
class GostWolfSeries:
    """Consecutive, already 13-month-smoothed observations and/or forecast anchors.

    Dates are (year, month). The first forecast anchor is explicitly dated;
    subsequent anchors are three months apart. No extrapolation, scale
    conversion, re-smoothing or filling missing history from the OST cycle.
    """

    version: Literal["1.0", "2.0"]
    source: str
    first_month: tuple[int, int]
    observed: tuple[float, ...]
    forecast_first_month: tuple[int, int] | None = None
    quarterly_forecast: tuple[float, ...] = ()
    forecast_source: str = ""
    dataset_ref: str = field(init=False)

    def __post_init__(self) -> None:
        if self.version not in ("1.0", "2.0") or not self.source.strip():
            raise ValueError("GOST Wolf inputs require a version (1.0 or 2.0) and source.")
        for date in (self.first_month, self.forecast_first_month):
            if date is not None and (
                not isinstance(date, tuple) or len(date) != 2 or any(type(v) is not int for v in date)
            ):
                raise ValueError("Wolf dates must be immutable (year, month) pairs.")
        if not self.observed and not self.quarterly_forecast:
            raise ValueError("GOST Wolf series must not be empty.")
        for series in (self.observed, self.quarterly_forecast):
            if not isinstance(series, tuple) or any(
                isinstance(w, bool) or not isinstance(w, (int, float)) or not isfinite(w) or w < 0
                for w in series
            ):
                raise ValueError("Wolf values must be immutable, finite and non-negative.")
        start = absolute_month_index(*self.first_month)
        if self.quarterly_forecast:
            if self.forecast_first_month is None or not self.forecast_source.strip():
                raise ValueError("Quarterly forecast requires dated anchors and a source.")
            if len(self.quarterly_forecast) < 2:
                raise ValueError("At least two quarterly anchors are required.")
            first = absolute_month_index(*self.forecast_first_month)
            if first > start + len(self.observed):
                raise ValueError("Gap between Wolf observations and quarterly forecast.")
            if first + 3 * (len(self.quarterly_forecast) - 1) < start + len(self.observed):
                raise ValueError("Forecast does not extend the available Wolf series.")
        elif self.forecast_first_month is not None or self.forecast_source:
            raise ValueError("Forecast metadata without quarterly values.")
        payload = json.dumps((
            self.version, self.source, self.first_month, self.observed,
            self.forecast_first_month, self.quarterly_forecast, self.forecast_source,
        ), separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "dataset_ref", "gost_wolf/sha256:" + sha256(payload.encode()).hexdigest())

    def monthly_value(self, month: int) -> float:
        """Use observations first, otherwise interpolate only inside forecast coverage."""
        offset = month - absolute_month_index(*self.first_month)
        if 0 <= offset < len(self.observed):
            return self.observed[offset]
        if offset >= len(self.observed) and self.forecast_first_month is not None:
            index, remainder = divmod(month - absolute_month_index(*self.forecast_first_month), 3)
            if 0 <= index < len(self.quarterly_forecast):
                left = self.quarterly_forecast[index]
                if not remainder:
                    return left
                if index + 1 < len(self.quarterly_forecast):
                    return left + (self.quarterly_forecast[index + 1] - left) * (remainder / 3)
        year, number = calendar_month_from_absolute_index(month)
        raise ValueError(f"GOST Wolf series has no coverage for {year:04d}-{number:02d}.")

    def mission_values(self, launch_year: int, lifetime_years: int) -> tuple[float, ...]:
        start = absolute_month_index(launch_year, 1)
        return tuple(self.monthly_value(start + i) for i in range(12 * lifetime_years))

    @property
    def metadata(self) -> tuple[tuple[str, str], ...]:
        return (
            ("gost_wolf_version", self.version),
            ("gost_wolf_source", self.source),
            ("gost_wolf_smoothing", "13_month_input_declared_not_recomputed"),
            ("gost_wolf_first_month", "%04d-%02d" % self.first_month),
            ("gost_wolf_observed_months", str(len(self.observed))),
            ("gost_wolf_forecast_source", self.forecast_source or "none"),
            ("gost_wolf_forecast_first", "%04d-%02d" % self.forecast_first_month
             if self.forecast_first_month else "none"),
            ("gost_wolf_forecast", "linear_between_quarterly_anchors" if self.quarterly_forecast else "none"),
            ("gost_wolf_dataset", self.dataset_ref),
        )
