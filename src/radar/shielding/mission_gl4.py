"""Offline, source-linear single-generation response for explicit mission runs."""

from __future__ import annotations

from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isfinite
from pathlib import Path
from typing import Any
import zlib

import numpy as np
from numpy.typing import NDArray

from radar.core.spectra import ShieldingDescriptor, Spectrum1D, TransformationStep
from radar.core.spectrum_ops import derive_spectrum, mark_spectrum_incomplete
from radar.core.types import (
    AssessmentMode,
    Particle,
    RadiationSource,
    SpectrumLocation,
    SpectrumOrdinateBasis,
    SpectrumQuantity,
)
from radar.core.units import Unit
from radar.data.integrity import validate_normative_resource_integrity
from radar.shielding import proton_al_secondary as inner
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    PROTON_AL_RANGE_RESOURCE,
    P_AL27_MF3_XS_RESOURCE,
    P_AL27_MF6_PROTON_PDF_RESOURCE,
    P_AL27_MF6_PROTON_YIELD_RESOURCE,
)

MODEL = "proton_secondary_gl4_basis"
SCHEMA = "radar.gl4.basis.v1"
RESOURCES = (
    PROTON_AL_RANGE_RESOURCE,
    P_AL27_MF3_XS_RESOURCE,
    P_AL27_MF6_PROTON_YIELD_RESOURCE,
    P_AL27_MF6_PROTON_PDF_RESOURCE,
)
_DEPTHS = (0.01, 0.1, 1.0, 3.0, 10.0)
_SIZES = {"gcr2": 449, "gcr4": 609, "sep2": 165, "sep4": 329, "ap8": 36, "ap9": 107}


def _coefficients(data: Any, shape: tuple[int, ...]) -> NDArray[np.float64]:
    a = np.asarray(data)
    if a.dtype.kind not in "fi" or a.shape != shape or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Invalid GL4 response coefficients.")
    a = a.astype(np.float64, copy=False)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class _Response:
    counts: NDArray[np.float64]
    below: NDArray[np.float64]
    cut150: NDArray[np.float64]
    outside: NDArray[np.float64]
    missing: tuple[bool, ...]
    # All five depths in the original v1 bundle reached the crossing budget.
    depth_budget_exceeded: bool = True

    @classmethod
    def parse(cls, obj: dict[str, Any], rows: int, cols: int) -> _Response:
        flags = tuple(obj["missing_mt3"])
        if len(flags) != rows or not all(type(v) is bool for v in flags):
            raise ValueError("Invalid GL4 attenuation flags.")
        return cls(
            _coefficients(obj["counts"], (rows, cols)),
            _coefficients(obj["below"], (rows,)),
            _coefficients(obj["cut150"], (rows,)),
            _coefficients(obj["outside"], (rows,)),
            flags,
        )


@dataclass(frozen=True)
class MissionGL4:
    fingerprint: str
    inputs: dict[str, tuple[float, ...]]
    outputs: dict[str, tuple[float, ...]]
    kernels: dict[tuple[str, float], _Response]

    @classmethod
    def load(cls, path: Path, expected_sha256: str) -> MissionGL4:
        from radar.erb.irene import AP9_MEV
        from radar.shielding.mission_grids import depth_windows, proton_windows

        with path.open("rb") as stream:
            raw = stream.read(16 * 1024**2 + 1)
        if len(raw) > 16 * 1024**2 or sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("GL4 bundle too large or SHA256 mismatch.")
        try:
            with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
                payload = stream.read(48 * 1024**2 + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError("Malformed GL4 gzip stream.") from exc
        if len(payload) > 48 * 1024**2:
            raise ValueError("Oversized decoded GL4 response.")
        try:
            data = json.loads(payload)
            outputs = proton_windows()
            resources = {
                name: validate_normative_resource_integrity(name).sha256 for name in RESOURCES
            }
            if (
                data["schema"] != SCHEMA
                or data["resources"] != resources
                or data["depth_steps"] != 24
                or data["threshold_mev"] != 150
                or data["normative_export_allowed"] is not False
                or {key: tuple(v) for key, v in data["outputs"].items()} != outputs
                or set(data["inputs"]) != set(_SIZES)
                or tuple(j["depth"] for j in data["jobs"]) != _DEPTHS
            ):
                raise ValueError("Incompatible GL4 tables, output windows or depth policy.")
            inputs = {}
            kernels = {}
            for key, size in _SIZES.items():
                axis = tuple(data["inputs"][key])
                if (
                    len(axis) != size
                    or not all(type(x) in (float, int) and isfinite(x) and x > 0 for x in axis)
                    or any(v >= w for v, w in zip(axis, axis[1:]))
                    or (key == "ap8" and axis != outputs["ap8"])
                ):
                    raise ValueError("Invalid GL4 input grid.")
                inputs[key] = axis
                cols = len(outputs[key[:3]]) - 1
                for j in data["jobs"]:
                    kernels[key, j["depth"]] = _Response.parse(
                        j["response"][key], size - int(key == "ap8"), cols
                    )
            if inputs["ap9"] == AP9_MEV:
                # The pinned v1 archive has one extended final interval. It
                # can only be split without recomputing the operator if every
                # incident basis coefficient in that interval is exactly zero.
                original = outputs["ap9"]
                outputs["ap9"] = (*original[:-1], AP9_MEV[-1])
                stop = load_normative_proton_al_range_table()
                for d in _DEPTHS:
                    edges = depth_windows(outputs, stop, d)["ap9"]
                    response = kernels["ap9", d]
                    if edges[:-2] != original[:-1] or response.counts[:, -1].any():
                        raise ValueError("Archived AP9 response cannot be split without recalculation.")
                    counts = np.pad(response.counts, ((0, 0), (0, 1)))
                    counts.setflags(write=False)
                    kernels["ap9", d] = replace(response, counts=counts)
            return cls(expected_sha256, inputs, outputs, kernels)
        except (KeyError, AttributeError, TypeError, OverflowError) as exc:
            raise ValueError("Malformed GL4 response.") from exc

    def has_depth(self, d: float) -> bool:
        return ("sep2", d) in self.kernels

    def _response(self, key: str, d: float) -> _Response:
        if (key, d) not in self.kernels:
            raise ValueError("No matching GL4 response for aluminium thickness.")
        return self.kernels[key, d]

    def _sphere_trace(self) -> tuple[tuple[str, str], ...]:
        # Neither the original archive nor the native collinear operator
        # contains angular parameters. Do not opt old projects in implicitly.
        return ()

    def secondary(self, spectrum: Spectrum1D, primary: Spectrum1D, d: float) -> Spectrum1D:
        temporal_contract = (
            spectrum.assessment_mode is AssessmentMode.PEAK
            and spectrum.quantity
            in (
                SpectrumQuantity.PEAK_DIFFERENTIAL_FLUX,
                SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX,
            )
            and spectrum.y_unit is Unit.DIFFERENTIAL_FLUX
        ) or (
            spectrum.assessment_mode is AssessmentMode.CUMULATIVE
            and spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
            and spectrum.y_unit is Unit.DIFFERENTIAL_FLUENCE
        )
        if (
            not temporal_contract
            or spectrum.location is not SpectrumLocation.ON_ORBIT
            or spectrum.shielding is not None
            or spectrum.particle is not Particle.PROTON
            or spectrum.x_unit is not Unit.MEV
            or primary.x_unit is not Unit.MEV
            or primary.temporal_basis != spectrum.temporal_basis
            or primary.mission_duration_s != spectrum.mission_duration_s
            or primary.angular_basis != spectrum.angular_basis
            or primary.shielding != ShieldingDescriptor("aluminium", d)
            or spectrum.y_unit is not primary.y_unit
            or primary.source != spectrum.source
            or spectrum.quantity != primary.quantity
            or primary.assessment_mode != spectrum.assessment_mode
            or primary.particle is not Particle.PROTON
            or primary.location is not SpectrumLocation.BEHIND_SHIELD
            or not all(isfinite(x) and x >= 0 for x in spectrum.y)
        ):
            raise ValueError("Unpaired GL4 proton spectra.")
        binned = spectrum.ordinate_basis is SpectrumOrdinateBasis.BIN_AVERAGE
        if spectrum.source is RadiationSource.ERB:
            key = "ap8" if binned else "ap9"
        elif spectrum.source in (RadiationSource.SEP, RadiationSource.GCR) and not binned:
            key = spectrum.source.value + (
                "2" if spectrum.x == self.inputs.get(spectrum.source.value + "2") else "4"
            )
        else:
            raise ValueError("Unsupported GL4 source.")
        edges = self.outputs[key[:3]]
        if key == "ap9":
            from radar.shielding.mission_grids import depth_windows

            edges = depth_windows(self.outputs, load_normative_proton_al_range_table(), d)[key]
        if (
            (spectrum.bin_edges if binned else spectrum.x) != self.inputs.get(key)
            or edges != primary.bin_edges
        ):
            raise ValueError("No matching GL4 input, exit grid or aluminium thickness.")
        response = self._response(key, d)
        y = np.asarray(spectrum.y, dtype=np.float64)
        counts = np.einsum("i,ij->j", y, response.counts)
        densities = tuple(float(v) for v in counts / np.diff(edges))
        missing = any(a and b > 0 for a, b in zip(response.missing, y, strict=True))
        outside = fsum(response.outside * y)
        cut = fsum(response.cut150 * y)
        below = fsum(response.below * y)
        if not all(isfinite(v) and v >= 0 for v in (*densities, outside, cut, below)):
            raise ValueError("Invalid GL4 fold.")
        step = TransformationStep(
            MODEL,
            "1",
            (
                ("gl4_sha256", self.fingerprint),
                ("basis", key),
                (
                    "incident_bin_operator",
                    "constant_on_ap8_bin" if binned else "linear_point_samples",
                ),
                ("incident_quadrature", "fixed_gl4_common_panels"),
                ("depth_steps", "24"),
                ("exit_binning", "exact_channel_count_sums"),
                ("threshold_mev", "150"),
                ("secondary_integral_above_threshold", str(cut)),
                ("secondary_integral_below_window", str(below)),
                ("unrepresented_incident_integral", str(outside)),
                ("time_multiplier", "none"),
                ("thickness_g_cm2", str(d)),
                ("depth_crossing_budget_exceeded", str(response.depth_budget_exceeded).lower()),
                ("mt3_policy", "complete_mapped_bin_or_unity"),
                ("secondary_generation", "single_collision_generation"),
                ("mf6_cm_to_lab_transform", "not_included"),
                ("secondary_angular_transport", "not_included"),
            ),
        )
        sphere = self._sphere_trace()
        refs: tuple[str, ...] = RESOURCES
        if sphere:
            overrides = dict(sphere)
            step = TransformationStep(
                "proton_secondary_gl4_solid_sphere", "1",
                tuple((k, v) for k, v in step.parameters if k not in overrides) + sphere,
            )
            refs = (*RESOURCES, "tendl/p-Al027.tendl.txt")
        sec = derive_spectrum(
            spectrum,
            x=primary.x,
            y=densities,
            model=f"{spectrum.model}+{step.name}",
            location=primary.location,
            shielding=primary.shielding,
            ordinate_basis=SpectrumOrdinateBasis.BIN_AVERAGE,
            bin_edges=edges,
            additional_dataset_refs=refs,
            transformation=step,
        )
        reasons = [
            inner.PROTON_AL_SECONDARY_ANGULAR_TRANSPORT_REASON,
            inner.PROTON_AL_SECONDARY_REFERENCE_FRAME_REASON,
            inner.PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
            inner.PROTON_AL_SECONDARY_DEPTH_CROSSING_QUADRATURE_REASON,
            "GL4 convergence of integrals does not certify individual exit channels or physical accuracy.",
        ]
        if sphere:
            reasons = [
                inner.PROTON_AL_SECONDARY_HIGHER_GENERATION_REASON,
                "R4: diagnostic solid sphere, classical CM-to-LAB; channel convergence not certified.",
                "R4: only paths within the CATIMA range table are represented.",
            ]
        if response.depth_budget_exceeded:
            reasons.append(inner.PROTON_AL_SECONDARY_PARTITION_BUDGET_REASON)
        if outside:
            reasons.append(inner.PROTON_AL_SECONDARY_SCREENED_DOMAIN_REASON)
        if missing:
            reasons.append(
                "MT3 does not cover every contributing interval; unity used where unsupported."
            )
        if below:
            reasons.append(
                "Represented secondaries below the published source energy window are excluded."
            )
        return mark_spectrum_incomplete(sec, *reasons)
