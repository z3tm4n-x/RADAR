"""Step 4.5: isolate base-grid and parent-wise Al depth refinements for real GL4 responses."""

from functools import partial
from math import inf, nextafter
from typing import cast
from unittest.mock import patch

import pytest

from radar.core.constants import DEFAULT_GCR_PIPELINE_ENERGY_GRID_MEV_PER_NUCLEON as OUT
from radar.core.spectra import Spectrum1D
from radar.core.types import Particle, RadiationSource, SpectrumQuantity
from radar.core.units import Unit
from radar.shielding import proton_al_secondary as inner
from radar.shielding.proton_al import log_bin_edges_from_centers
from radar.shielding.proton_incident_panels import (
    IncidentPanelQuadrature,
    calculate_secondary_panel_spectra,
)
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from scripts import secondary_depth_bisection as bisection
from scripts import stage4_secondary_batch_operator as batch
from scripts.stage4_secondary_panel_batch import panel_weights


def test_real_depth_refinement_keeps_gl4_and_matches_direct_81_bins() -> None:
    # One uninterrupted entrance panel: four response energies for either depth.
    source = Spectrum1D(
        x=(40.125, 40.625),
        y=(1.0, 3.0),
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE,
        quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
        particle=Particle.PROTON,
        source=RadiationSource.GCR,
        model="depth_probe",
    )
    rows: list[batch.Row] = [{"x": source.x, "y": source.y, "mode": "cumulative"}]
    coarse = batch.job(rows, 0.1, preflight=False, builder=panel_weights)
    assert coarse == batch.job(rows, 0.1, preflight=False, builder=panel_weights, depth_steps=24)
    fine = batch.job(rows, 0.1, preflight=False, builder=panel_weights, depth_steps=48)
    direct = calculate_secondary_panel_spectra(
        sources=(source,),
        stopping_table=load_normative_proton_al_range_table(),
        kernel=load_normative_secondary_proton_kernel(),
        thickness_g_cm2=0.1,
        output_energy_centers_mev=OUT,
        options=IncidentPanelQuadrature(subdivisions=1),
        depth_steps=48,
        survival_integration_steps=64,
    )
    assert coarse["energies_sha256"] == fine["energies_sha256"]
    assert coarse["physical_response_calls"] == fine["physical_response_calls"] == 4
    assert direct.diagnostics["response_evaluations"] == 4
    assert coarse["depth_budget_exceeded"] == fine["depth_budget_exceeded"]
    assert fine["depth_budget_exceeded"] == direct.diagnostics["depth_partition_budget_exceeded"]
    assert coarse["depth_crossings"] == fine["depth_crossings"]
    assert fine["depth_crossings"] == direct.diagnostics["depth_output_crossing_count"]

    before, after = coarse["rows"][0], fine["rows"][0]
    (expected,) = direct.spectra
    assert before["edges_mev"] == after["edges_mev"] == expected.bin_edges
    assert before["counts"] != after["counts"]  # Guard against ignoring depth_steps.
    assert after["integral"] > 0
    assert len(expected.y) == 81
    for value, actual in zip(expected.y, after["density_per_mev"], strict=True):
        if value == 0:
            assert actual == 0
        else:
            assert nextafter(value, -inf) <= actual <= nextafter(value, inf)


@pytest.mark.parametrize("invalid", [False, True, 0, -1, 12, 25, 96, 24.0, 48.0, "48", None])
def test_only_integer_depth_steps_24_and_48_are_allowed(invalid: object) -> None:
    row: batch.Row = {"x": (40.125, 40.625), "y": (1.0, 3.0), "mode": "peak"}
    with pytest.raises(ValueError, match="depth"):
        batch.job([row], 0.1, preflight=True, builder=panel_weights, depth_steps=cast(int, invalid))


def test_bisection_halves_every_real_depth_panel_including_table_knots() -> None:
    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    xs = kernel.nonelastic_cross_section
    assert xs is not None
    knots = inner._secondary_incident_energy_knots(kernel=kernel, stopping_table=stop)
    energy = 40.375
    intervals = partial(
        inner._depth_quadrature_intervals,
        entrance_energy_mev=energy,
        thickness_g_cm2=0.1,
        stopping_table=stop,
        incident_energy_knots_mev=knots,
    )
    parents = intervals(depth_steps=24)
    uniform = intervals(depth_steps=48)
    # Two mapped material/reaction boundaries split the base grid. Changing
    # 24 to 48 alone leaves two of these 26 actual intervals untouched.
    assert (len(parents), len(uniform), len(set(parents) & set(uniform))) == (26, 50, 2)

    # Observe the arguments actually delivered to the real kernel, not just
    # the candidate child partition computed by the bisection helper.
    with patch.object(
        inner,
        "_single_incident_secondary_response",
        wraps=inner._single_incident_secondary_response,
    ) as call:
        response = partial(
            call,
            thickness_g_cm2=0.1,
            depth_steps=24,
            stopping_table=stop,
            incident_energy_knots=knots,
            exit_depth_knots_g_cm2=(),
            kernel=kernel,
            output_centers_mev=OUT,
            output_edges_mev=log_bin_edges_from_centers(OUT),
            survival_integration_steps=64,
            optical_depth_table=inner._build_nonelastic_optical_depth_table(
                stopping_table=stop, cross_section_table=xs
            ),
            reuse_birth_survival_partition=True,
        )
        original = dict(response.keywords)
        ((e, counts, _),) = bisection.sample(response, [energy], workers=1)
        assert e == energy and len(counts) == 81 and sum(counts) > 0
        assert response.keywords == original
        call.assert_called_once()
        observed = dict(call.call_args.kwargs)
        midpoints = observed["exit_depth_knots_g_cm2"]
        assert observed == dict(
            original, entrance_energy_mev=energy, exit_depth_knots_g_cm2=midpoints
        )
    children = intervals(depth_steps=24, exit_depth_knots_g_cm2=midpoints)
    assert len(children) == 52
    for (a, b), left, right in zip(parents, children[::2], children[1::2], strict=True):
        middle = a + (b - a) / 2
        assert (left, right) == ((a, middle), (middle, b))
    assert intervals(depth_steps=24) == parents


@pytest.mark.parametrize(("steps", "extra"), [(48, ()), (24, (0.03,))])
def test_bisection_rejects_nonbaseline_partitions(steps: int, extra: tuple[float, ...]) -> None:
    response = partial(
        inner._single_incident_secondary_response,
        depth_steps=steps,
        exit_depth_knots_g_cm2=extra,
    )
    with pytest.raises(ValueError, match="24-step fallback"):
        bisection._bisected(response, entrance_energy_mev=40.375)
