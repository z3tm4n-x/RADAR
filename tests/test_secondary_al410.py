"""Independently soluble slab, no CATIMA or TENDL files needed."""

from types import SimpleNamespace as Record

import numpy as np

from scripts import check_secondary_al410 as check


def test_cross_section_jump_keeps_left_and_right_limits():
    table = Record(
        energy_mev=(1.0, 2.0, 3.0),
        sigma_barn=(0.0, 4.0, 4.0),
        discontinuities=(Record(energy_mev=2.0, left_sigma_barn=0.0),),
    )
    x = [0.0, 1.5, np.nextafter(2.0, 0), 2.0, 2.5, 4.0]
    np.testing.assert_array_equal(check.sigma(table, x), [0, 0, 0, 4, 4, 0])


def test_depth_first_fold_conserves_both_incident_bases(monkeypatch):
    # Identity ranges, no attenuation. Reaction rate 1 only on [1,3].
    def xs(e, y):
        return Record(energy_mev=e, sigma_barn=y, discontinuities=())

    edges = (0.0, 200.0)
    p = Record(
        mt=5,
        incident_energy_mev=(1.0, 3.0),
        yield_value=(1.0, 1.0),
        pdf_incident_energy_mev=(1.0, 3.0),
        emitted_energy_mev_by_incident=((0.0, 2.0),) * 2,
        pdf_per_mev_by_incident=((0.5, 0.0),) * 2,
    )
    k = Record(
        products=[p],
        nonelastic_cross_section=xs(edges, (0.0, 0.0)),
        cross_sections_by_mt={5: xs((1.0, 3.0), (1 / check.TARGET,) * 2)},
        incident_energy_support=Record(maximum_mev=200.0),
    )
    s = Record(energy_mev=edges, range_g_cm2=edges, stopping_mev_cm2_g=(1.0, 1.0))
    monkeypatch.setattr(check, "load_normative_proton_al_range_table", lambda: s)
    monkeypatch.setattr(check, "load_normative_secondary_proton_kernel", lambda: k)
    # At depth z in [0,1], integrate either source from 1+z to 3+z:
    # incident mass = 4+2z. Uniform emission on [0,2] and residual 1-z
    # yield probabilities 0.45, z/2, 0 in the respective output intervals.
    point = ([0.0, 4.0], np.array([[0.0, 4.0], [0.0, 0.0]]), False)
    bins = ([0.0, 2.0, 4.0], np.array([[1.0, 3.0], [0.0, 0.0]]), True)
    windows = ([0.1, 1.0, 2.0, 3.0],) * 2
    for result in check.Transfer().solve(1.0, (point, bins), windows, 6):
        np.testing.assert_allclose(result, [[2.25, 4 / 3, 0], [0, 0, 0]], atol=1e-14)
