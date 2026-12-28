"""Synthetic ion spectra and projects. No external transport or archive imports."""
from __future__ import annotations

from typing import Any

from radar.core.products import SpectrumProduct
from radar.core.spectra import ModelReference, ParticleSpecies, Spectrum1D, TransformationStep
from radar.core.types import (
    AngularBasis, AssessmentMode, Particle, RadiationProductKind, RadiationSource,
    SpectrumAxisKind, SpectrumCompleteness, SpectrumLocation, SpectrumQuantity, TemporalBasis,
)
from radar.core.units import Unit
from radar.core.project import CalculationConfig, MissionConfig, OrbitConfig, ShieldingConfig
from radar.core.result import (
    NORMATIVE_RELEASE_COMPONENT, CalculationResult, ComponentStatus, InputDataInfo,
)

SHA = "a" * 64


def _config() -> CalculationConfig:
    return CalculationConfig(
        mission=MissionConfig(launch_year=2026, lifetime_years=5),
        orbit=OrbitConfig.circular(altitude_km=35786.0, inclination_deg=0.0),
        shielding=ShieldingConfig(thicknesses_g_cm2=(0.01, 0.1)),
    )


def _result(config: CalculationConfig, *, name: str = "synthetic_source") -> CalculationResult:
    return (
        CalculationResult(config=config)
        .set_input_data_info(InputDataInfo(
            name=name,
            source="synthetic dispatch witness",
            table_id=name,
            values=(("dataset_sha256", SHA), ("normative_export_allowed", "false")),
        ))
        .set_component_status(NORMATIVE_RELEASE_COMPONENT, ComponentStatus.INCOMPLETE)
    )


def _product(*, source: RadiationSource = RadiationSource.SEP, peak: bool = False,
             trace: tuple[str, ...] = ("55.8",), **changes: Any) -> SpectrumProduct:
    kind = (RadiationProductKind.MISSION_FLUENCE if not peak else
            RadiationProductKind.MAXIMUM_FLUX if source is RadiationSource.GCR else
            RadiationProductKind.PEAK_FLUX)
    quantity = (SpectrumQuantity.DIFFERENTIAL_FLUENCE if not peak else
                SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX if source is RadiationSource.GCR else
                SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX)
    temporal = (TemporalBasis.MISSION_TOTAL if not peak else
                TemporalBasis.SOURCE_MAXIMUM if source is RadiationSource.GCR else
                TemporalBasis.SEP_PEAK)
    values: dict[str, Any] = {
        "x": (10., 30., 80.), "y": (2., 2., 2.),
        "x_unit": Unit.MEV_PER_NUCLEON,
        "y_unit": (Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY if peak else
                   Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY),
        "quantity": quantity, "particle": Particle.HZE, "source": source,
        "model": "synthetic_pipeline_source", "axis_kind": SpectrumAxisKind.KINETIC_ENERGY_PER_NUCLEON,
        "angular_basis": AngularBasis.OMNIDIRECTIONAL_4PI, "temporal_basis": temporal,
        "assessment_mode": AssessmentMode.PEAK if peak else AssessmentMode.CUMULATIVE,
        "mission_duration_s": None if peak else 123456789.,
        "location": SpectrumLocation.ON_ORBIT, "species": ParticleSpecies("Fe", 26, 56),
        "model_reference": ModelReference("synthetic_pipeline_source", "1", ("synthetic",), ("synthetic",)),
        "transformation_chain": tuple(TransformationStep(f"source_mass_{i}", "1", (
            ("source_tabulated_mass_parameter", value),
        )) for i, value in enumerate(trace)), "completeness": SpectrumCompleteness.COMPLETE,
    }
    values.update(changes)
    return SpectrumProduct(kind, Spectrum1D(**values), "Synthetic source")
