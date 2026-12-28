"""Hand-computable LET mixture and fail-closed stage 4.8 cases."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from radar.core.profiles import ERB_PROJECT_PROFILES
from radar.core.spectra import ParticleSpecies, TransformationStep
from radar.core.types import AssessmentMode, RadiationSource, SpectrumCompleteness
from radar.data import audit
from radar.erb import irbem, irene_cli
from radar.gcr.parameters import get_ost_gcr_ion_parameters
from radar.gcr.source_spectra import OST_GCR_SOURCE_VERSION
from radar.pipelines.catima_hze import calculate_catima_hze_products
from radar.pipelines.hze_output import hze_shielding_output_tables
from radar.shielding.let_combined import combine_hze_let_spectra
from hze_fixtures import _config, _product
from test_catima_hze_transport import table


@pytest.mark.parametrize("monthly", [False, True])
def test_access_trace_does_not_certify_local_channels(monkeypatch, monthly):
    import numpy as np
    from radar.geomagnetic import ost_penetration as ost
    from radar.geomagnetic.rigidity import RigidityGrid

    grid = RigidityGrid((1.0, 2.0))
    if monthly:
        monkeypatch.setattr(ost, "monthly_access", lambda *a, **k: np.ones((60, 2)))
        trace, _ = ost.build_monthly_ost_penetration(_config(), grid)
    else:
        monkeypatch.setattr(ost, "mission_access", lambda *a, **k: (1.0, 1.0))
        trace = ost.build_ost_penetration_function_for_config(config=_config(), rigidity_grid=grid)
    assert dict(trace.parameters)["individual_channel_convergence_certified"] == "false"
    assert any("R3:" in reason for reason in trace.incomplete_reasons)


@pytest.mark.parametrize("peak", [False, True])
def test_exact_two_species_let_preimages_and_bin_widths(peak):
    # Unit incident density over [1,5]. Fe LET: (1,1),(2,5),(3,1),(5,1).
    # Two slopes give 1/2 and 3/2; plateau at 1 gives 2 in [1,2).
    # Mn: constant 5 (upper edge included), incident density 2.
    t = table()
    fe = replace(
        t,
        rows=tuple(
            replace(
                r, stopping_electronic_mev_cm2_g=5000.0 if r.energy_mev_per_nucleon == 2 else 1000.0
            )
            if r.material_z == 14
            else r
            for r in t.rows
        ),
    )
    mn = replace(
        t,
        rows=tuple(
            replace(
                r,
                z=25,
                mass_parameter_u=55.0,
                stopping_electronic_mev_cm2_g=5000.0 if r.material_z == 14 else 55.0,
            )
            for r in t.rows
        ),
        right_limit_al=replace(
            t.right_limit_al, z=25, mass_parameter_u=55.0, stopping_electronic_mev_cm2_g=55.0
        ),
    )
    products = (
        _product(peak=peak, x=(1.0, 5.0), y=(1.0, 1.0)),
        _product(
            peak=peak,
            x=(1.0, 5.0),
            y=(2.0, 2.0),
            trace=("55",),
            species=ParticleSpecies("Mn", 25, 55),
        ),
    )
    result = calculate_catima_hze_products(
        products=products,
        tables={25: mn, 26: fe},
        thicknesses_g_cm2=(0.0,),
        assessment_mode=AssessmentMode.PEAK if peak else AssessmentMode.CUMULATIVE,
        let_edges=(0.0, 1.0, 2.0, 5.0),
    )
    a, b = [c.let_product.spectrum for c in result.cases]
    assert a.y == pytest.approx((0.0, 2.5, 0.5))
    assert b.y == pytest.approx((0.0, 0.0, 8 / 3))
    total = combine_hze_let_spectra(hze_let_spectra=(a, b))
    assert total.bin_edges == (0.0, 1.0, 2.0, 5.0)
    assert total.y == pytest.approx((0.0, 2.5, 9.5 / 3))
    assert total.mission_duration_s == products[0].spectrum.mission_duration_s
    assert total.y_unit == a.y_unit == b.y_unit
    assert sum(v * w for v, w in zip(total.y, (1.0, 1.0, 3.0))) == pytest.approx(12.0)


@pytest.mark.parametrize("z", [84, 85, 86, 87, 88, 89, 91])
@pytest.mark.parametrize(
    "fault", [None, "nonzero", "wrong_version", "wrong_mass", "not_total", "sep"]
)
def test_proven_model_zero_is_not_a_zero_fill(z, fault):
    p = next(p for p in get_ost_gcr_ion_parameters().values() if p.z == z)
    mass = str(p.mass_number + (fault == "wrong_mass"))
    step = TransformationStep(
        "gcr_source_spectrum",
        "other" if fault == "wrong_version" else OST_GCR_SOURCE_VERSION,
        (
            ("component", "main" if fault == "not_total" else "total"),
            ("source_tabulated_mass_parameter", mass),
        ),
    )
    src = RadiationSource.SEP if fault == "sep" else RadiationSource.GCR
    product = _product(
        source=src,
        species=ParticleSpecies(p.symbol, z, round(p.mass_number)),
        transformation_chain=(step,),
        y=(0.0, 1e-100 if fault == "nonzero" else 0.0, 0.0),
    )
    for thickness in (0.0, 1.0):
        result = calculate_catima_hze_products(
            products=(product,),
            tables={},
            thicknesses_g_cm2=(thickness,),
            assessment_mode=AssessmentMode.CUMULATIVE,
            let_edges=(0.0, 1.0),
        )
        (case,) = result.cases
        assert case.source_zero_by_model is (fault is None)
        assert (case.energy_product is not None) == (thickness == 0.0)
        assert case.let_product is case.transport is None
        assert (
            result.completeness is SpectrumCompleteness.INCOMPLETE
            and not result.normative_export_allowed
        )
        assert any("unavailable" in s for s in result.incomplete_reasons) == bool(fault)
        ledger = hze_shielding_output_tables(
            source=src,
            native_result=result,
            shielded_products=result.products,
            let_products=(),
            backend_id="catima_bounded",
        )[-1]
        row = dict(zip((c.key for c in ledger.columns), ledger.rows[0].cells, strict=True))
        assert row["source_integral"] == (None if fault else 0.0)
        assert row["input_case"] == ("missing_pair" if fault else "model_zero")
        assert row["mapped_let_integral"] is None


def test_active_ion_cannot_be_excluded_even_on_an_all_zero_grid():
    step = TransformationStep(
        "gcr_source_spectrum",
        OST_GCR_SOURCE_VERSION,
        (("component", "total"), ("source_tabulated_mass_parameter", "55.8")),
    )
    result = calculate_catima_hze_products(
        products=(
            _product(source=RadiationSource.GCR, transformation_chain=(step,), y=(0.0, 0.0, 0.0)),
        ),
        tables={},
        thicknesses_g_cm2=(3.0,),
        assessment_mode=AssessmentMode.CUMULATIVE,
        let_edges=(0.0, 1.0),
    )
    assert not result.cases[0].source_zero_by_model
    assert "unavailable" in result.incomplete_reasons[0]


@pytest.mark.parametrize("model,blocked", [("AE8/AP8", 7), ("AE9/AP9", 3)])
def test_verified_does_not_mean_approved_or_include_external_binaries(
    model, blocked, synthetic_default_catima, monkeypatch
):
    scope = audit.DataAuditScope.for_profile(ERB_PROJECT_PROFILES[model])
    report = audit.audit_normative_resources(strict=True, scope=scope)
    payload = json.loads(report.to_json())
    assert payload["audited_inputs_intact"] and not payload["release_ready"]
    assert report.error_count == payload["qualification_finding_count"] == blocked
    original = audit.validate_normative_resource_integrity

    def corrupt(path):
        if path == "stopping/proton_si_let.csv":
            raise ValueError("wrong SHA256")
        return original(path)

    monkeypatch.setattr(audit, "validate_normative_resource_integrity", corrupt)
    damaged = audit.audit_normative_resources(strict=True, scope=scope)
    assert not damaged.audited_inputs_intact and not damaged.release_ready
    assert damaged.qualification_finding_count == blocked - 1
    assert any(v.code == "integrity_mismatch" for v in damaged.findings)


def test_wrong_or_missing_irbem_does_not_select_another_model(monkeypatch):
    monkeypatch.setattr(irbem, "import_module", lambda _: SimpleNamespace(__version__="0.0"))
    with pytest.raises(irbem.IrbemError, match="0.8.0"):
        irbem.irbem_binary_sha256()

    def missing(_):
        raise ImportError

    monkeypatch.setattr(irbem, "import_module", missing)
    with pytest.raises(irbem.IrbemError, match="no fallback"):
        irbem.irbem_binary_sha256()


def test_missing_or_changed_local_irene_cannot_be_used(tmp_path):
    with pytest.raises(irene_cli.IreneError, match="Missing"):
        irene_cli.verify_installation(tmp_path)
    folder = tmp_path / "win64" / "bin"
    folder.mkdir(parents=True)
    (folder / "CmdLineIrene.exe").write_bytes(b"synthetic test only")
    with pytest.raises(irene_cli.IreneError, match="SHA-256"):
        irene_cli.verify_installation(tmp_path)
