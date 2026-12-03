from math import fsum

import pytest

from radar.nuclear.tendl import TendlIncidentEnergySupport
from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_al_secondary import _secondary_exit_mappings
from radar.shielding.proton_al_survival import Al27NonelasticCrossSectionTable
from radar.validation.secondary_mt3_partition import split_mt3_mapping


@pytest.mark.parametrize(
    "bounds,depth,flags",
    [
        ((1.0, 15.0), 3.0, [False, True, False]),  # lower exit AND upper birth boundary
        ((3.0, 6.0), 3.0, [True]),  # upper birth endpoint is exactly the last MT3 knot
        ((6.0, 8.0), 3.0, [False]),
        ((1.0, 2.0), 3.0, [False]),
        ((1.0, 15.0), 0.0, [False, True, False]),
    ],
)
def test_split_preserves_original_count_measure(
    bounds: tuple[float, float], depth: float, flags: list[bool]
) -> None:
    stop = ProtonAlRangeEnergyTable((1.0, 10.0, 20.0), (1.0, 10.0, 20.0), (1.0, 1.0, 1.0))
    xs = Al27NonelasticCrossSectionTable(
        3,
        (3.0, 9.0),
        (1.0, 1.0),
        incident_energy_support=TendlIncidentEnergySupport(3.0, 9.0, "test"),
    )
    (m,) = _secondary_exit_mappings(
        output_centers_mev=(sum(bounds) / 2,),
        output_edges_mev=bounds,
        stopping_table=stop,
        cross_section_table=xs,
        residual_thickness_g_cm2=depth,
    ).mappings
    pieces = split_mt3_mapping(m, stop, xs)
    assert [p.attenuation_supported for p in pieces] == flags
    assert all(p.output_index == m.output_index for p in pieces)
    assert fsum(p.output_width_mev for p in pieces) == pytest.approx(bounds[1] - bounds[0])
    assert (pieces[0].birth_lower_mev, pieces[-1].birth_upper_mev) == pytest.approx(
        (bounds[0] + depth, bounds[1] + depth)
    )
    for a, b in zip(pieces, pieces[1:]):
        assert (a.output_upper_mev, a.birth_upper_mev) == (b.output_lower_mev, b.birth_lower_mev)
