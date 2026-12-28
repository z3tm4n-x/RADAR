"""What part of a transported bin is supported by the reaction data?"""

from dataclasses import replace
import json
from math import exp

import pytest

from radar.core.spectra import Spectrum1D
from radar.core.types import (
    Particle,
    RadiationSource,
    SpectrumCompleteness,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.nuclear.tendl import TendlIncidentEnergySupport
from radar.shielding.primary_balance import primary_balance
from radar.shielding.proton_al import ProtonAlRangeEnergyTable
from radar.shielding.proton_al_survival import (
    Al27NonelasticCrossSectionTable,
    apply_proton_nonelastic_survival_to_primary_spectrum,
)

RANGE = ProtonAlRangeEnergyTable((1.0, 300.0), (1.0, 300.0), (1.0, 1.0))
SOURCE = Spectrum1D(
    x=(185.0, 200.0),
    y=(1.0, 1.0),
    x_unit=Unit.MEV,
    y_unit=Unit.DIFFERENTIAL_FLUENCE,
    quantity=SpectrumQuantity.DIFFERENTIAL_FLUENCE,
    particle=Particle.PROTON,
    source=RadiationSource.SEP,
    model="unit box",
    ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
    bin_edges=(180.0, 195.0, 210.0),
)
PROBABILITY = exp(-6.02214076e23 / 26.9815385 * 3.0e-24 * 10.0)


def transport(
    source: Spectrum1D, low: float = 1.0, high: float = 200.0, d: float = 10.0
) -> Spectrum1D:
    return apply_proton_nonelastic_survival_to_primary_spectrum(
        spectrum=source,
        stopping_table=RANGE,
        thickness_g_cm2=d,
        reconstruct_bins=True,
        cross_section_table=Al27NonelasticCrossSectionTable(
            mt=3,
            energy_mev=(low, high),
            sigma_barn=(3.0, 3.0),
            incident_energy_support=TendlIncidentEnergySupport(
                minimum_mev=low,
                maximum_mev=high,
                dataset_ref="synthetic",
            ),
        ),
    )


@pytest.mark.parametrize("centre", [181.0, 190.0, 194.0])
def test_mt3_split_in_entrance_energy_not_exit_centre(centre: float) -> None:
    result = transport(replace(SOURCE, x=(centre, 200.0)))
    # Incident 180..190 exits below the window, 190..200 has MT3,
    # 200..210 lacks full support; the latter straddles the exit bins.
    assert result.y == pytest.approx(((10 * PROBABILITY + 5) / 15, 5 / 15))
    assert result.completeness == SpectrumCompleteness.INCOMPLETE
    meta = dict(result.transformation_chain[-1].parameters)
    assert json.loads(meta["mt3_mixed_bins_zero_based"]) == [0]
    assert json.loads(meta["mt3_unknown_upper_density_by_bin"]) == pytest.approx(
        {"0": 1 / 3, "1": 1 / 3}
    )
    assert float(meta["mt3_covered_survived"]) == pytest.approx(10 * PROBABILITY)
    assert float(meta["mt3_covered_removed"]) == pytest.approx(10 * (1 - PROBABILITY))
    assert float(meta["mt3_unknown_csda_upper"]) == pytest.approx(10)
    assert result.integral_conserved() == pytest.approx(10 * PROBABILITY + 10)


@pytest.mark.parametrize(
    ("low", "high", "known"),
    [(1.0, 300.0, 20.0), (185.0, 300.0, 15.0), (185.0, 197.0, 2.0), (185.0, 194.0, 0.0)],
)
def test_both_support_limits(low: float, high: float, known: float) -> None:
    result = transport(SOURCE, low, high)
    meta = dict(result.transformation_chain[-1].parameters)
    assert float(meta["mt3_unknown_csda_upper"]) == pytest.approx(20 - known)
    assert result.integral_conserved() == pytest.approx(20 - known + known * PROBABILITY)


def test_point_sample_split_integrates_slope() -> None:
    # Density E-180. The split falls between the samples at 195 and 210.
    source = replace(
        SOURCE,
        x=(180.0, 195.0, 210.0),
        y=(0.0, 15.0, 30.0),
        ordinate_basis=SpectrumOrdinateBasis.POINT_SAMPLE,
        bin_edges=None,
    )
    meta = dict(transport(source).transformation_chain[-1].parameters)
    assert float(meta["mt3_unknown_csda_upper"]) == pytest.approx(250.0)


def test_csda_does_not_merge_stop_floor_and_window() -> None:
    source = replace(SOURCE, x=(3.0, 15.0), bin_edges=(0.5, 6.0, 25.0))
    table = ProtonAlRangeEnergyTable((1.0, 20.0), (1.0, 20.0), (1.0, 1.0))
    parts = dict(primary_balance(source, table, 5.0, (2.0, 8.0, 12.0), (1.0, 1.0)))
    assert parts.pop("csda_supported_exit_mev") == "2..12"
    assert {k: float(v) for k, v in parts.items()} == pytest.approx(
        {
            "csda_input": 24.5,
            "csda_outside_table": 5.5,
            "csda_stopped": 4.0,
            "csda_below_range_floor": 1.0,
            "csda_below_window": 1.0,
            "csda_in_window": 10.0,
            "csda_above_window": 3.0,
        }
    )
    with pytest.raises(ArithmeticError, match="balance"):
        primary_balance(source, table, 5.0, (2.0, 8.0, 12.0), (1.0, 0.0))
