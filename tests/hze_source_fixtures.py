"""Source and orbit witnesses shared by the CATIMA integration tests."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

import radar.gcr.pipeline_shielding as gcr
import radar.sep.pipeline_shielding as sep
from radar.core.products import SpectrumProduct
from radar.core.profiles import (
    OST_134_1044_2007_DOCUMENT, MethodologyProfile, SourceModelFamily, SourceModelMetadata,
)
from radar.core.project import (
    CalculationConfig, MethodologyConfig, MissionConfig, OrbitConfig, ShieldingConfig,
)
from radar.core.spectra import ParticleSpecies
from radar.core.types import AssessmentMode, DoseQuantity, Particle, RadiationSource, SpectrumAxisKind
from radar.core.units import Unit
from radar.gcr.model import GcrModelInput, GcrModelResult
from radar.output_tables import OutputTable, TableCell
from radar.sep.model import SepModelInput, SepModelResult
from hze_fixtures import _product

SOURCES = (RadiationSource.GCR, RadiationSource.SEP)
DATASET_SHA = "a" * 64
SHIELDS = (.01, .1, 1., 3., 10.)


def _products(source: RadiationSource) -> tuple[SpectrumProduct, ...]:
    hze = tuple(_product(source=source, peak=peak) for peak in (False, True))
    if source is RadiationSource.GCR:
        return hze
    # SepModelResult always requires a proton mission fluence. The zero witness
    # leaves the HZE particle-balance test isolated; no peak proton is fabricated.
    proton = _product(
        source=source, particle=Particle.PROTON, species=ParticleSpecies("p", 1, 1),
        axis_kind=SpectrumAxisKind.KINETIC_ENERGY, x_unit=Unit.MEV,
        y_unit=Unit.DIFFERENTIAL_FLUENCE, y=(0., 0., 0.),
    )
    return (proton, *hze)


def _metadata(source: RadiationSource) -> SourceModelMetadata:
    return SourceModelMetadata(
        source=source, model_family=SourceModelFamily.OST_134_1044_2007,
        name=f"synthetic_{source.value}_fixture", document=OST_134_1044_2007_DOCUMENT,
    )


@dataclass(frozen=True)
class _GcrFixture:
    @property
    def metadata(self) -> SourceModelMetadata:
        return _metadata(RadiationSource.GCR)

    def calculate(self, model_input: GcrModelInput) -> GcrModelResult:
        products = _products(RadiationSource.GCR)
        return GcrModelResult(
            spectra=tuple(p.spectrum for p in products), products=products,
            lifetime_years=model_input.lifetime_years, model=self.metadata.name,
            document=self.metadata.document,
        )


@dataclass(frozen=True)
class _SepFixture:
    @property
    def metadata(self) -> SourceModelMetadata:
        return _metadata(RadiationSource.SEP)

    def calculate(self, model_input: SepModelInput) -> SepModelResult:
        products = _products(RadiationSource.SEP)
        return SepModelResult(
            spectrum=products[0].spectrum, products=products,
            lifetime_years=model_input.lifetime_years,
            exceedance_probability=model_input.exceedance_probability,
            model=self.metadata.name, document=self.metadata.document,
        )


def _config(
    mode: AssessmentMode, *, lifetime: int = 1,
    profile: MethodologyProfile = MethodologyProfile.OST_134_1044_2007,
    shields: tuple[float, ...] = SHIELDS,
) -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=lifetime),
        orbit=OrbitConfig.circular(35786., 0.),
        shielding=ShieldingConfig(thicknesses_g_cm2=shields),
        methodology=MethodologyConfig(profile=profile), assessment_mode=mode,
        dose_quantity=(DoseQuantity.DOSE_RATE if mode is AssessmentMode.PEAK
                       else DoseQuantity.ACCUMULATED_DOSE),
        dose_unit=Unit.RAD_PER_SECOND if mode is AssessmentMode.PEAK else Unit.RAD,
    )


@pytest.fixture
def isolated_orbit(monkeypatch: pytest.MonkeyPatch) -> None:
    def identity(
        *, products: tuple[SpectrumProduct, ...], config: CalculationConfig, _joint_access: object = None,
    ) -> SimpleNamespace:
        assert _joint_access is None, "An isolated source must not receive joint orbital access."
        del config
        return SimpleNamespace(
            products=products, penetration=SimpleNamespace(model="synthetic_identity_orbit", parameters=()),
            rigidity_grid=SimpleNamespace(values_gv=(1., 2.)),
        )

    def forbid_legacy(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        pytest.fail("Native selection must not load or execute legacy HZE/LET tables.")

    for source in SOURCES:
        monkeypatch.setattr(
            f"radar.pipelines.{source.value}.apply_ost_geomagnetic_penetration_to_{source.value}_products",
            identity,
        )
        monkeypatch.setattr(
            f"radar.{source.value}.pipeline_shielding.calculate_{source.value}_hze_shielding_spectrum",
            forbid_legacy,
        )
    monkeypatch.setattr("radar.shielding.resources.load_normative_hze_al_range_tables", forbid_legacy)
    monkeypatch.setattr("radar.shielding.resources.load_normative_hze_si_let_tables", forbid_legacy)


def _row(table: OutputTable) -> dict[str, TableCell]:
    assert len(table.rows) == 1
    return dict(zip((column.key for column in table.columns), table.rows[0].cells, strict=True))


def _api(source: RadiationSource) -> tuple[Any, Any, Any]:
    if source is RadiationSource.GCR:
        return gcr, gcr.calculate_gcr_shielding_let_products_for_thickness, gcr.calculate_gcr_shielding_let_products
    return sep, sep.calculate_sep_shielding_let_products_for_thickness, sep.calculate_sep_shielding_let_products


def _forbid_legacy(monkeypatch: pytest.MonkeyPatch, module: Any, source: RadiationSource) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Selected native transport must never call legacy HZE transport/LET")
    for suffix in ("hze_shielding_spectrum", "let_products"):
        monkeypatch.setattr(module, f"calculate_{source.value}_{suffix}", forbidden)
