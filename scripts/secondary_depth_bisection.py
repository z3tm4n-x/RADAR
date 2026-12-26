"""Split each actual Al depth panel, including intervals bounded by table knots."""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial

from radar.shielding import proton_al_secondary as inner
from scripts import check_secondary_gl4_mission45 as gl4
from scripts import stage4_secondary_batch_operator as batch


def _bisected(
    response: batch.Response, *, entrance_energy_mev: float
) -> inner._SingleIncidentResponse:
    if (
        not isinstance(response, partial)
        or response.func is not inner._single_incident_secondary_response
    ):
        raise ValueError("Expected the fixed monoenergetic response.")
    kw = response.keywords
    if kw["depth_steps"] != 24 or kw["exit_depth_knots_g_cm2"] or kw.get("active_exit_cells"):
        raise ValueError("Bisection requires the original 24-step fallback partition.")
    intervals = partial(
        inner._depth_quadrature_intervals,
        entrance_energy_mev=entrance_energy_mev,
        thickness_g_cm2=kw["thickness_g_cm2"],
        depth_steps=kw["depth_steps"],
        stopping_table=kw["stopping_table"],
        incident_energy_knots_mev=kw["incident_energy_knots"],
    )
    parents = intervals()
    midpoints = tuple(a + (b - a) / 2 for a, b in parents)
    if not all(a < m < b for (a, b), m in zip(parents, midpoints, strict=True)):
        raise ValueError("No representable interior depth midpoint.")
    # The kernel accepts extra integration boundaries. Here they are NOT
    # physical exit crossings; keep the original crossing diagnostics.
    children = intervals(exit_depth_knots_g_cm2=midpoints)
    if children != tuple(
        pair for (a, b), m in zip(parents, midpoints, strict=True) for pair in ((a, m), (m, b))
    ):
        raise ValueError("Depth partition is not exactly the parent-wise bisection.")
    result: inner._SingleIncidentResponse = response(
        entrance_energy_mev=entrance_energy_mev, exit_depth_knots_g_cm2=midpoints
    )
    return result


def sample(
    response: batch.Response, energies: list[float], *, workers: int
) -> Iterable[batch.Sample]:
    refined = partial(_bisected, response)
    if workers == 1:
        return batch._serial(refined, energies)
    return gl4._sample(refined, energies, workers=workers)
