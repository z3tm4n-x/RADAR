from math import inf, nan, nextafter

import pytest

from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig, ShieldingConfig
from radar.core.result import CalculationResult
from radar.core.types import AssessmentMode, RadiationProductKind, RadiationSource
from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from radar.pipelines import erb, gcr, sep
from radar.pipelines.catima_hze import CatimaHzePipelineResult, CatimaHzeProductCase
from radar.pipelines.hze_output import hze_shielding_output_tables
from radar.pipelines.shield_ids import shield_table_id_token
from radar.pipelines.srim_hze import SrimHzePipelineResult, SrimHzeProductCase


_SHIELDS = (0.1, nextafter(0.1, inf))


def _result():
    return CalculationResult(
        CalculationConfig(
            MissionConfig(2026, 5),
            OrbitConfig.circular(altitude_km=400.0, inclination_deg=51.6),
            shielding=ShieldingConfig(_SHIELDS),
        )
    )


def test_source_table_ids_remain_unchanged_for_existing_default_shields():
    for t in (*ShieldingConfig().thicknesses_g_cm2, 0.0, 1e-10):
        assert shield_table_id_token(t) == format(t, ".12g").replace("-", "m").replace(".", "_")


@pytest.mark.parametrize("value", [nan, inf, -inf, -0.5])
def test_nonphysical_shield_tokens_rejected(value):
    with pytest.raises(ValueError):
        shield_table_id_token(value)


@pytest.mark.parametrize("pipeline", [sep, gcr, erb])
def test_legacy_source_prefixes_preserve_both_tables_in_real_result_container(pipeline):
    assert format(_SHIELDS[0], ".12g") == format(_SHIELDS[1], ".12g")
    result = _result()
    for t in _SHIELDS:
        table = output_table_from_rows(
            table_id="spectrum",
            title="source test",
            kind=OutputTableKind.SPECTRUM,
            columns=(OutputTableColumn("value", "Value"),),
            rows=({"value": t},),
        )
        prefix = pipeline._shielding_table_prefix(
            thickness_g_cm2=t,
            product_kind=RadiationProductKind.MISSION_FLUENCE,
        )
        (prefixed,) = pipeline._prefixed_output_tables(prefix=prefix, tables=(table,))
        result = result.set_output_table(prefixed)
    source = pipeline.__name__.rsplit(".", 1)[-1]
    assert [t.table_id for t in result.output_tables] == [
        f"{source}_t0_1_mission_fluence_spectrum",
        f"{source}_t0_10000000000000002_mission_fluence_spectrum",
    ]
    assert tuple(t.rows[0].cells[0] for t in result.output_tables) == _SHIELDS


@pytest.mark.parametrize(
    "provider,case_type,result_type",
    [
        ("srim_observed_bounded", SrimHzeProductCase, SrimHzePipelineResult),
        ("catima_bounded", CatimaHzeProductCase, CatimaHzePipelineResult),
    ],
)
def test_native_hze_table_ids_already_roundtrip_both_shields(provider, case_type, result_type):
    result = _result()
    for t in _SHIELDS:
        case = case_type(
            RadiationProductKind.MISSION_FLUENCE,
            RadiationSource.GCR,
            89,
            t,
            None,
            None,
            None,
            None,
            ("missing native pair",),
        )
        (ledger,) = hze_shielding_output_tables(
            source=RadiationSource.GCR,
            native_result=result_type(AssessmentMode.CUMULATIVE, (case,)),
            shielded_products=(),
            let_products=(),
            backend_id=provider,
        )
        result = result.set_output_table(ledger)
    assert [float(dict(t.metadata)["thickness_g_cm2"]) for t in result.output_tables] == list(
        _SHIELDS
    )
    assert len({t.table_id for t in result.output_tables}) == 2
    for table, t in zip(result.output_tables, _SHIELDS, strict=True):
        assert f"_al_{repr(t)}_cumulative_support_ledger" in table.table_id
