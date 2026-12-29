"""AP9: an inaccessible exit interval cannot inherit primary counts."""

from dataclasses import replace
from math import fsum

import numpy as np
import pytest

from radar.erb.irene import AP9_KNOTS_MEV, AP9_MEV
from radar.erb.irene_shielding import incident_spectrum
from radar.erb.shielding import calculate_erb_proton_shielding_spectrum
from radar.shielding.mission_grids import depth_windows, proton_windows
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables


@pytest.fixture(scope="module")
def tables() -> ShieldingNormativeTables:
    return load_normative_shielding_tables(include_hze=False)


@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("depth", [0.00010245025112634907, 0.01, 0.1, 1.0, 3.0, 10.0, 150.0])
def test_ap9_last_panel_balance_and_thresholds(
    tables: ShieldingNormativeTables,
    peak: bool,
    depth: float,
) -> None:
    # A linear ramp on the final incident interval, with exact area and
    # antiderivative. Neither the previous bin nor any TENDL path contributes.
    source = incident_spectrum("AP9", np.zeros(len(AP9_KNOTS_MEV)), peak=peak, seconds=100.0)
    source = replace(source, y=(*source.y[:-1], 2.0))
    result = calculate_erb_proton_shielding_spectrum(
        spectrum=source,
        tables=tables,
        thickness_g_cm2=depth,
        include_secondary_protons=False,
    )
    a, b = AP9_MEV[-2:]
    table = tables.proton_al_range
    # Use NumPy instead of the production table or bin integrators.
    energy, ranges = table.energy_mev, table.range_g_cm2
    cutoff = float(np.interp(np.interp(b, energy, ranges) - depth, ranges, energy))
    edges = result.total.bin_edges
    assert edges and edges[-1] == b == 2000.0
    assert edges == depth_windows(proton_windows(full_protons=True), table, depth)["ap9"]
    hi = min(edges, key=lambda x: abs(x - cutoff))
    assert hi == pytest.approx(cutoff, rel=1e-14)
    for spectrum in (result.primary, result.primary_survived, result.total):
        assert spectrum.bin_edges == edges
        assert all(v == 0.0 for lo, v in zip(edges, spectrum.y) if lo >= hi)
        assert spectrum.integral_conserved() == pytest.approx(b - a, rel=1e-12)
        # A step at any bin edge must give exactly the integral of the
        # incoming linear function from its physical preimage to 2000 MeV.
        for i, t in enumerate(edges):
            entrance = float(np.interp(np.interp(t, energy, ranges) + depth, ranges, energy))
            expected = (b - a) - min(b - a, max(0.0, entrance - a)) ** 2 / (b - a)
            actual = fsum(
                v * (hi - lo) for lo, hi, v in zip(edges[i:], edges[i + 1 :], spectrum.y[i:])
            )
            assert actual == pytest.approx(expected, abs=1e-9)


def test_keep_secondary_window_after_all_primaries_stop(tables: ShieldingNormativeTables) -> None:
    source = incident_spectrum("AP9", np.ones(len(AP9_KNOTS_MEV)), peak=False, seconds=1.0)
    depth = tables.proton_al_range.range_at_energy(2000.0) + 1.0
    result = calculate_erb_proton_shielding_spectrum(
        spectrum=source,
        tables=tables,
        thickness_g_cm2=depth,
        include_secondary_protons=False,
    )
    assert not any(result.primary.y)
    assert result.primary.bin_edges == proton_windows(full_protons=True)["ap9"]
