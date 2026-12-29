"""Step 4.5 acceptance controls that need no private mission archives."""

from dataclasses import replace

import pytest

from radar.core.spectra import ModelReference, Spectrum1D, TransformationStep
from radar.core.types import RadiationSource
from radar.core.units import Unit
from radar.erb.shielding import calculate_erb_proton_shielding_spectrum
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.geomagnetic.ost_mission import MISSION_ACCESS_VERSION
from radar.shielding.resources import ShieldingNormativeTables, load_normative_shielding_tables
from radar.validation.source_grid_matrix import LET_THRESHOLDS, SHIELDS
from scripts import check_stage45_identity as check
from scripts.check_stage45_matrix import combined
from scripts.stage4_secondary_batch_inputs import VERSIONS
from scripts.stage4_secondary_batch_operator import Row, digest


@pytest.fixture(scope="module")
def tables() -> ShieldingNormativeTables:
    return load_normative_shielding_tables(include_hze=False)


def _binned(particle: str, peak: bool) -> Spectrum1D:
    return check._historical(
        dict(
            sampling={
                "particle": particle,
                "product_kind": "maximum_flux" if peak else "mission_fluence",
            },
            x=[1.5, 3.0, 6.0],
            edges=[1.0, 2.0, 4.0, 8.0],
            y=[1.0, 4.0, 2.0],
            unit=(Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE).value,
            incomplete_reasons=["archived warning"],
        )
    )


@pytest.mark.parametrize("source", [RadiationSource.GCR, RadiationSource.SEP])
def test_m1_requires_current_proton_source_and_zh2(source: RadiationSource) -> None:
    gcr = source is RadiationSource.GCR
    version = OST_GCR_SOURCE_VERSION if gcr else VERSIONS["sep"]
    first = TransformationStep(
        "gcr_source_spectrum" if gcr else "sep_normative_source_spectrum",
        version,
        (("ost_v2_v3_rest_energy_mev", "938"),) if gcr else (),
    )
    orbit = TransformationStep(
        "geomagnetic_penetration", MISSION_ACCESS_VERSION, (("zh2_rest_energy_mev", "938"),),
    )
    s = replace(
        _binned("proton", True), source=source, model_reference=ModelReference("test", version),
        transformation_chain=(first, orbit),
    )
    check._check_m1_proton(s)
    for wrong in (
        replace(orbit, version="appendix_zh_mission_access_v3"),
        replace(orbit, parameters=()),
        replace(orbit, parameters=(("zh2_rest_energy_mev", "938.2720813"),)),
    ):
        with pytest.raises(ValueError, match="Zh.2"):
            check._check_m1_proton(replace(s, transformation_chain=(first, wrong)))
    if gcr:
        old = "ost_134_1044_2007_change_2_appendix_v_v7"
        for stale in (
            replace(s, model_reference=ModelReference("test", old)),
            replace(s, transformation_chain=(replace(first, version=old), orbit)),
            replace(s, transformation_chain=(replace(first, parameters=()), orbit)),
            replace(s, transformation_chain=(
                replace(first, parameters=(("ost_v2_v3_rest_energy_mev", "938.2720813"),)), orbit,
            )),
        ):
            with pytest.raises(ValueError, match="M1 GCR"):
                check._check_m1_proton(stale)


@pytest.mark.parametrize("particle", ["proton", "electron"])
@pytest.mark.parametrize("peak", [False, True])
def test_native_bins_and_counts_across_depths(
    particle: str,
    peak: bool,
    tables: ShieldingNormativeTables,
) -> None:
    s = _binned(particle, peak)
    check._zero(s, tables)
    for d in SHIELDS[1:]:
        r, out = check._positive(s, d, tables)
        assert out.y_unit == s.y_unit
        if particle == "electron":
            assert out.bin_edges[0] == 0.01 and out.bin_edges[-len(s.bin_edges):] == s.bin_edges
            assert r["below_exit_window"] == 0
        else:
            # This archived 4.5 check explicitly requests the original proton window.
            assert out.bin_edges == s.bin_edges
        assert sum(
            r[name]
            for name in (
                "below_range_floor_or_stopped",
                "below_exit_window",
                "represented_csda",
                "above_exit_window",
            )
        ) == pytest.approx(17.0)
        assert r["integral"] + r["nonelastic_reduction"] == pytest.approx(r["represented_csda"])
        if particle == "proton":
            assert r["proton_let_covered"] == pytest.approx(out.integral_conserved())
        else:
            assert "proton_let_covered" not in r


@pytest.mark.parametrize("peak", [False, True])
def test_add_secondaries_on_exact_native_edges_and_preserve_let(
    tables: ShieldingNormativeTables, peak: bool
) -> None:
    s = _binned("proton", peak)
    _, survived = check._positive(s, 0.1, tables)
    # Unequal channels and two excluded strips; no rescaling by time.
    edges = (0.5, 1.0, 1.25, 2.0, 3.5, 4.0, 8.0, 12.0)
    r: Row = dict(xy_sha256=digest((s.x, s.y)), counts=[99, 2, 4, 1, 2, 7, 88], integral=16)
    result = combined(s, survived, r, edges, tables)
    assert result["integral"] == pytest.approx(survived.integral_conserved() + 16)
    assert result["let"] == pytest.approx(result["integral"])
    assert result["omitted"] == 0
    assert result["counts"] == pytest.approx(
        [v * width + add for v, width, add in zip(survived.y, (1, 2, 4), (6, 3, 7), strict=True)]
    )
    with pytest.raises(ValueError, match="Particle balance"):
        combined(s, survived, dict(r, integral=17), edges, tables)


def test_identity_rejects_mislabeled_metadata_despite_equal_numbers(
    tables: ShieldingNormativeTables,
) -> None:
    s = _binned("proton", True)
    out = calculate_erb_proton_shielding_spectrum(
        spectrum=s, tables=tables, thickness_g_cm2=0.0
    ).total
    assert out.y == s.y
    with pytest.raises(ValueError, match="metadata"):
        check._metadata(s, replace(out, incomplete_reasons=("other",)), 0.0)
    with pytest.raises(ValueError, match="metadata"):
        check._metadata(s, replace(out, transformation_chain=s.transformation_chain), 0.0)


def test_global_window_and_consistency_checks(tables: ShieldingNormativeTables) -> None:
    s = _binned("electron", False)
    _, out = check._positive(s, 0.01, tables)
    empty = replace(out, y=(0.0,) * len(out.x))
    with pytest.raises(ValueError, match="balance"):
        check._window(s, empty, 0.01, tables)
    assert check._pair(empty, empty)["status"] == "UNSCORED"
    assert check._pair(empty, out)["status"] == check._pair(out, empty)["status"] == "FAILED"
    assert check._pair(out, out)["status"] == "PASSED"


def test_unchanged_integral_does_not_conceal_bin_failures_or_zero_transitions() -> None:
    source = _binned("proton", True)
    before = replace(source, y=(101.0, 0.0, 0.0))
    after = replace(source, y=(100.0, 0.5, 0.0))
    result = check._pair(before, after)
    assert result["status"] == "PASSED" and result["integral_percent"] == 0
    assert (
        result["both_zero_bins"] == result["zero_transitions"] == result["both_positive_bins"] == 1
    )
    assert result["worst_positive_bin"]["percent"] == 1
    assert [r["percent"] for r in result["failed_bins"]] == [1, 100]
    assert check._pair(after, before)["failed_bins"][0]["percent"] is None


def test_ion_must_preserve_mapped_counts_and_threshold_order() -> None:
    source: Row = dict(integral_unit="cm^-2", integral=9.0)
    v: Row = dict(
        source_integral=9.0,
        supported_exit_integral=9.0,
        represented_integral=9.0,
        outside_al_domain_integral=0.0,
        unresolved_low_residual_integral=0.0,
        below_output_window_integral=0.0,
        above_output_window_integral=0.0,
        outside_si_domain_integral=1.0,
        mapped_let_integral=8.0,
        **{f"let_ge_{t:g}": 1.0 for t in LET_THRESHOLDS},
    )
    row: Row = dict(
        source="gcr",
        mode="cumulative",
        z=2,
        shield_g_cm2=0.0,
        key="gcr:cumulative:2",
        status="INCOMPLETE",
        integral_unit="cm^-2",
        metadata_verified=True,
        missing_pair=False,
        zero_energy_identity=True,
        values=v,
    )
    assert check._ion(row, source)
    with pytest.raises(ValueError, match="balance"):
        check._ion(dict(row, values=dict(v, mapped_let_integral=7.0)), source)
    with pytest.raises(ValueError, match="Non-nested"):
        check._ion(dict(row, values=dict(v, let_ge_100=2.0)), source)
    with pytest.raises(ValueError, match="metadata"):
        check._ion(dict(row, metadata_verified=False), source)


def test_missing_catima_pair_is_never_a_successful_zero() -> None:
    source: Row = dict(
        integral_unit="cm^-2", integral=0.0, product=dict(spectrum=dict(y=[0.0, 0.0]))
    )
    row: Row = dict(
        source="gcr",
        mode="cumulative",
        z=84,
        shield_g_cm2=0.0,
        key="gcr:cumulative:84",
        status="INCOMPLETE",
        integral_unit="cm^-2",
        missing_pair=True,
        source_exactly_zero_on_declared_grid=True,
        values=None,
    )
    assert not check._ion(row, source)
    with pytest.raises(ValueError, match="Missing ion"):
        check._ion(dict(row, values=dict(source_integral=0.0)), source)
