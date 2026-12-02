"""Provider-independent proton Si diagnostic; no private bundles required."""

import json
from dataclasses import replace

import pytest

from radar.core.products import SpectrumProduct
from radar.core.spectra import ParticleSpecies, ShieldingDescriptor
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumAxisKind,
    SpectrumLocation,
    SpectrumOrdinateBasis,
)
from radar.core.units import Unit
from radar.pipelines.hze_output import hze_shielding_output_tables
from radar.shielding.proton_si_let import ProtonSiLetTable
from test_catima_hze_pipeline import options as catima_options
from test_srim_hze_pipeline import _product
from test_srim_runtime_policy_output import _options as srim_options


THICKNESS = 0.123456789012345


def _inputs(provider, source, peak):
    ion = _product(source=source, peak=peak)
    options = srim_options() if provider == "srim" else catima_options()
    mode = AssessmentMode.PEAK if peak else AssessmentMode.CUMULATIVE
    result = options.calculate(
        products=(ion,), thicknesses_g_cm2=(THICKNESS,), assessment_mode=mode
    )
    model = f"synthetic+{source.value}_proton_al_shielding_primary_survival_secondary"
    energy = replace(
        ion.spectrum,
        x=(1.5, 3.0, 6.0),
        y=(2.0, 4.0, 8.0),
        bin_edges=(1.0, 2.0, 4.0, 8.0),
        particle=Particle.PROTON,
        species=ParticleSpecies("p", 1, 1),
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY,
        ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
        x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUX if peak else Unit.DIFFERENTIAL_FLUENCE,
        model=model,
        model_reference=replace(ion.spectrum.model_reference, name=model),
        shielding=ShieldingDescriptor("Al", THICKNESS),
        location=SpectrumLocation.BEHIND_SHIELD,
    )
    return SpectrumProduct(ion.kind, energy), {
        "source": source,
        "native_result": result,
        "let_products": (),
        "backend_id": options.backend_id,
    }


@pytest.mark.parametrize("provider", ["srim", "catima"])
@pytest.mark.parametrize("source", [RadiationSource.SEP, RadiationSource.GCR])
@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_native_totals_use_only_passed_si_range_in_selected_mode(provider, source, peak, enabled):
    proton, batch = _inputs(provider, source, peak)
    # Deliberately different from packaged Si energies. No global Si table reload, no
    # use of the ion provider for proton stopping, no extension to missing energies.
    table = ProtonSiLetTable((2.5, 6.0), (0.28, 0.21), (0.28, 0.21), (0.0, 0.0))
    result = hze_shielding_output_tables(
        **batch,
        shielded_products=(proton,),
        diagnostic_proton_si=table if enabled else None,
    )
    diagnostic = [t for t in result if t.table_id.endswith("_proton_let_behind_al")]
    assert len(diagnostic) == int(enabled)
    if not enabled:
        return
    t = diagnostic[0]
    meta = dict(t.metadata)
    assert repr(THICKNESS) in t.table_id and provider in t.table_id and source.value in t.table_id
    assert t.rows and meta["let_role"] == "proton_diagnostic" and meta["source"] == source.value
    assert meta["normative_export_allowed"] == "false" and meta["completeness"] == "incomplete"
    assert meta["input_table_id"] == result[0].table_id
    assert float(meta["covered_energy_integral"]) == 1.5 * 4 + 2 * 8
    assert float(meta["omitted_energy_integral"]) == 2 + 0.5 * 4 + 2 * 8
    assert (
        t.columns[1].unit
        == (Unit.DIFFERENTIAL_LET_FLUX if peak else Unit.DIFFERENTIAL_LET_FLUENCE).value
    )
    edges = json.loads(meta["bin_edges"])
    assert sum(
        row.cells[1] * (b - a) for row, a, b in zip(t.rows, edges, edges[1:])
    ) == pytest.approx(22.0)
    assert any("only the overlap" in r for r in json.loads(meta["incomplete_reasons"]))


@pytest.mark.parametrize("which", ["missing", "primary_only", "duplicate", "disjoint"])
def test_unavailable_native_diagnostic_does_not_fabricate_zero(which):
    p, batch = _inputs("catima", RadiationSource.SEP, False)
    ps = (p,) if which == "disjoint" else (p, p) if which == "duplicate" else ()
    if which == "primary_only":
        ps = (SpectrumProduct(p.kind, replace(p.spectrum, model="primary")),)
    table = ProtonSiLetTable((10.0, 20.0), (0.4, 0.3), (0.4, 0.3), (0.0, 0.0))
    result = hze_shielding_output_tables(**batch, shielded_products=ps, diagnostic_proton_si=table)
    diag = next(t for t in result if t.table_id.endswith("_proton_let_behind_al"))
    assert not diag.rows and dict(diag.metadata)["availability"] == "unavailable"
    assert float(dict(diag.metadata)["shielding_areal_density_g_cm2"]) == THICKNESS
