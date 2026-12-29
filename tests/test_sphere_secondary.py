"""Centred-sphere ray identities, independent scalar transport and mission binding."""

from dataclasses import replace
from math import hypot, sqrt
from pathlib import Path
import numpy as np
import pytest

from radar.__main__ import main
from radar.core.profiles import MethodologyProfile
from radar.core.types import AssessmentMode
from radar.shielding import sphere_secondary as ss
from radar.shielding import proton_al_secondary as inner
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)
from radar.validation.stage4_spectra import (
    STAGE4_REFERENCE_SCENARIOS,
    build_stage4_reference_config,
)


def test_sphere_intersections_and_orientation() -> None:
    for d in (0.01, 1.0, 10.0):
        for r in (0.0, 0.2 * d, 0.9 * d, d):
            assert ss.incoming_path(d, r, 1.0) == pytest.approx(d - r)
            assert ss.incoming_path(d, r, -1.0) == pytest.approx(d + r)
            assert ss.incoming_path(d, r, 0.0) == pytest.approx(sqrt(d * d - r * r))
            for mu in np.linspace(-1.0, 1.0, 51):
                h = ss.incoming_path(d, r, float(mu))
                assert 0 <= h <= 2 * d
                # Trace upstream in Cartesian coordinates; surface must be reached.
                assert hypot(r + h * mu, h * sqrt(1 - mu**2)) == pytest.approx(d, rel=2.0e-15)
    for args in ((1.0, 1.01, 0.0), (1.0, 0.5, -1.1), (1.0, -0.01, 0.0), (1.0, 0.2, float("nan"))):
        with pytest.raises(ValueError):
            ss.incoming_path(*args)


def test_optical_agrees_with_scalar_on_each_segment() -> None:
    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    assert kernel.nonelastic_cross_section is not None
    tab = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=kernel.nonelastic_cross_section
    )
    e = np.asarray(tab.energy_mev)
    nodes = np.concatenate((e, 0.25 * e[:-1] + 0.75 * e[1:]))
    actual = ss._Optical(stop, kernel)(nodes)
    np.testing.assert_allclose(
        actual, [tab.optical_depth_at(v) for v in nodes], rtol=1.0e-12, atol=2.0e-15
    )


def test_ray_transport_matches_independent_scalar_path(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    assert kernel.nonelastic_cross_section is not None
    optics = inner._build_nonelastic_optical_depth_table(
        stopping_table=stop, cross_section_table=kernel.nonelastic_cross_section
    )
    # Include near-stopping births, a backward ray, and an incident path crossing 200.
    samples = [
        (25.15, 0.5, 1.0, 0.4),
        (100.1, 50.75, -1.0, 0.2),
        (199.95, 21.5, 0.25, 0.3),
        (60.3, 10.0, 0.0, 0.1),
    ]
    monkeypatch.setattr(ss, "_births", lambda *_: iter([tuple(map(np.array, zip(*samples)))]))
    d = 3.0
    expected = []
    grid = np.array(stop.energy_mev)

    def derivative(e: float) -> float:
        j = grid.searchsorted(e)
        return float((stop.range_g_cm2[j] - stop.range_g_cm2[j - 1]) / (grid[j] - grid[j - 1]))

    for e, b, mu, mass in samples:
        h = min(d, stop.range_at_energy(b) - stop.range_g_cm2[0])
        r = h / 2
        e0 = stop.energy_at_range(stop.range_at_energy(e) + ss.incoming_path(d, r, mu))
        out = stop.range_at_energy(b) - r
        p = optics.survival_factor(output_energy_mev=stop.energy_at_range(out), input_energy_mev=b)
        if e0 <= 200:
            p *= optics.survival_factor(output_energy_mev=e, input_energy_mev=e0)
        expected.append((e0, out, h * mass * p * derivative(e) / derivative(e0)))
    (batch,) = ss._rays(d, ss.Orders(radius=1), stop, kernel)
    np.testing.assert_allclose(np.column_stack(batch), expected, rtol=1.0e-12)


def test_projection_matches_direct_fold_for_all_four_grids() -> None:
    stop = load_normative_proton_al_range_table()
    kernel = load_normative_secondary_proton_kernel()
    cfg = replace(
        build_stage4_reference_config(
            STAGE4_REFERENCE_SCENARIOS[0],
            AssessmentMode.PEAK,
            profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
        ),
        mission_grid_v3=True,
    )
    job = ss.SphereMissionGL4.for_config(cfg)
    orders = ss.Orders(1, 1, 4, 2)
    d = 1.0
    response = ss.build_sphere_depth(job.inputs, job.outputs, d, orders)
    # Integrate the same geometry without a matrix. Nonconstant input exposes
    # swapped basis columns and treating AP8 as point samples.
    y = {k: np.linspace(1.0, 5.0, len(job.inputs[k]) - int(k == "ap8")) for k in ss.KEYS}
    windows = job.outputs.copy()
    cutoff = np.interp(np.interp(2000., stop.energy_mev, stop.range_g_cm2) - d,
                       stop.range_g_cm2, stop.energy_mev)
    assert windows["ap9"][-1] == 2000.
    windows["ap9"] = (*windows["ap9"][:-1], float(cutoff), 2000.)
    direct = {k: np.zeros(len(windows[k[:3]]) + 1) for k in ss.KEYS}
    for entry, residual, weights in ss._rays(d, orders, stop, kernel):
        out = np.interp(residual, stop.range_g_cm2, stop.energy_mev)
        for k in ss.KEYS:
            edges = windows[k[:3]]
            if k == "ap8":
                pos = np.searchsorted(job.inputs[k], entry, side="right") - 1
                source = np.where(
                    (pos >= 0) & (pos < len(y[k])), y[k][pos.clip(0, len(y[k]) - 1)], 0.0
                )
            else:
                source = np.interp(entry, job.inputs[k], y[k], left=0.0, right=0.0)
            direct[k] += np.bincount(
                np.searchsorted(edges, out, side="right"),
                weights=weights * source,
                minlength=len(edges) + 1,
            )
    for k in ss.KEYS:
        item = response[k, d]
        assert item.counts.sum() > 0 and any(item.missing)
        np.testing.assert_allclose(y[k] @ item.counts, direct[k][1:-1], rtol=1.0e-11, atol=1.0e-15)
        assert y[k] @ item.below == pytest.approx(direct[k][0], rel=1.0e-11)
        assert direct[k][-1] == 0.0


@pytest.mark.parametrize("opts", [[], ["--mission-gl4", "any", "--mission-gl4-sha256", "a" * 64]])
def test_cli_requires_new_output_and_disallows_collinear_archive(tmp_path: Path, opts: list[str]) -> None:
    original = tmp_path / "old.json"
    original.write_text("unchanged", encoding="utf-8")
    assert main(["run", str(original), "--sphere-secondaries", *opts]) == 1
    assert main(["run", str(original), "--sphere-secondaries", "-o", str(original), *opts]) == 1
    assert original.read_text(encoding="utf-8") == "unchanged"
