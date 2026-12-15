"""Methodology profiles supported by RADAR."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from radar.core.types import RadiationSource


class MethodologyProfile(StrEnum):
    """Calculation methodology profile."""

    OST_134_1044_2007 = "ost_134_1044_2007"
    OST_WITH_GOST_SEP = "ost_with_gost_sep"
    OST_WITH_GOST_GCR = "ost_with_gost_gcr"
    OST_WITH_GOST_SEP_GCR = "ost_with_gost_sep_gcr"
    OST_WITH_AE8_AP8_ERB = "ost_with_ae8_ap8_erb"
    OST_WITH_AE8_AP8_MCILWAIN = "ost_with_ae8_ap8_mcilwain"
    OST_WITH_IRENE_ERB = "ost_with_irene_erb"
    CUSTOM = "custom"


class SourceModelFamily(StrEnum):
    """Source model family selected by a methodology profile."""

    OST_134_1044_2007 = "ost_134_1044_2007"
    GOST_SEP = "gost_sep"
    GOST_GCR = "gost_gcr"
    AE8_AP8 = "ae8_ap8"
    AE8_AP8_MCILWAIN = "ae8_ap8_mcilwain"
    IRENE_AE9_AP9 = "irene_ae9_ap9"
    CUSTOM = "custom"


# Keep the historical config/file default separate from the new-project default.
DEFAULT_METHODOLOGY_PROFILE = MethodologyProfile.OST_134_1044_2007
DEFAULT_ENGINEERING_PROFILE = MethodologyProfile.OST_WITH_IRENE_ERB
ERB_PROJECT_PROFILES = {
    "AE8/AP8": MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
    "AE9/AP9": DEFAULT_ENGINEERING_PROFILE,
}
DEFAULT_CATIMA_PROFILES = frozenset({DEFAULT_METHODOLOGY_PROFILE, *ERB_PROJECT_PROFILES.values()})

OST_134_1044_2007_DOCUMENT = "OST 134-1044-2007"
GOST_SEP_DOCUMENT = "GOST SEP"
GOST_GCR_DOCUMENT = "GOST GCR"
AE8_AP8_RADBELT_DOCUMENT = "NASA/NSSDC AE8/AP8 RADBELT"
AE8_AP8_FIELDS_DOCUMENT = "ECSS-E-ST-10-04C Table 9-1"
IRENE_DOCUMENT = "AFRL IRENE AE9/AP9 1.58.001 User's Guide"


@dataclass(frozen=True)
class MethodologyProfileSpec:
    """Explicit calculation-methodology specification."""

    profile: MethodologyProfile
    documents: tuple[str, ...]
    uses_ost_134_1044_2007: bool
    uses_gost_sep: bool
    uses_gost_gcr: bool
    is_custom: bool = False

    def __post_init__(self) -> None:
        if not self.documents:
            msg = "Methodology profile must reference at least one document."
            raise ValueError(msg)

        if self.is_custom and self.profile is not MethodologyProfile.CUSTOM:
            msg = "Only custom methodology profile may be marked custom."
            raise ValueError(msg)

        if not self.is_custom and self.profile is MethodologyProfile.CUSTOM:
            msg = "Custom methodology profile must be marked custom."
            raise ValueError(msg)

        if self.uses_gost_sep and GOST_SEP_DOCUMENT not in self.documents:
            msg = "GOST SEP profile must reference GOST SEP document."
            raise ValueError(msg)

        if self.uses_gost_gcr and GOST_GCR_DOCUMENT not in self.documents:
            msg = "GOST GCR profile must reference GOST GCR document."
            raise ValueError(msg)

        if self.uses_ost_134_1044_2007 and OST_134_1044_2007_DOCUMENT not in self.documents:
            msg = "OST methodology profile must reference OST 134-1044-2007."
            raise ValueError(msg)


METHODOLOGY_PROFILE_SPECS: dict[MethodologyProfile, MethodologyProfileSpec] = {
    MethodologyProfile.OST_134_1044_2007: MethodologyProfileSpec(
        profile=MethodologyProfile.OST_134_1044_2007,
        documents=(OST_134_1044_2007_DOCUMENT,),
        uses_ost_134_1044_2007=True,
        uses_gost_sep=False,
        uses_gost_gcr=False,
    ),
    MethodologyProfile.OST_WITH_GOST_SEP: MethodologyProfileSpec(
        profile=MethodologyProfile.OST_WITH_GOST_SEP,
        documents=(
            OST_134_1044_2007_DOCUMENT,
            GOST_SEP_DOCUMENT,
        ),
        uses_ost_134_1044_2007=True,
        uses_gost_sep=True,
        uses_gost_gcr=False,
    ),
    MethodologyProfile.OST_WITH_GOST_GCR: MethodologyProfileSpec(
        profile=MethodologyProfile.OST_WITH_GOST_GCR,
        documents=(
            OST_134_1044_2007_DOCUMENT,
            GOST_GCR_DOCUMENT,
        ),
        uses_ost_134_1044_2007=True,
        uses_gost_sep=False,
        uses_gost_gcr=True,
    ),
    MethodologyProfile.OST_WITH_GOST_SEP_GCR: MethodologyProfileSpec(
        profile=MethodologyProfile.OST_WITH_GOST_SEP_GCR,
        documents=(
            OST_134_1044_2007_DOCUMENT,
            GOST_SEP_DOCUMENT,
            GOST_GCR_DOCUMENT,
        ),
        uses_ost_134_1044_2007=True,
        uses_gost_sep=True,
        uses_gost_gcr=True,
    ),
    MethodologyProfile.OST_WITH_AE8_AP8_ERB: MethodologyProfileSpec(
        profile=MethodologyProfile.OST_WITH_AE8_AP8_ERB,
        documents=(
            OST_134_1044_2007_DOCUMENT,
            AE8_AP8_RADBELT_DOCUMENT,
        ),
        uses_ost_134_1044_2007=True,
        uses_gost_sep=False,
        uses_gost_gcr=False,
    ),
    MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN: MethodologyProfileSpec(
        profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
        documents=(OST_134_1044_2007_DOCUMENT, AE8_AP8_RADBELT_DOCUMENT, AE8_AP8_FIELDS_DOCUMENT),
        uses_ost_134_1044_2007=True,
        uses_gost_sep=False,
        uses_gost_gcr=False,
    ),
    MethodologyProfile.OST_WITH_IRENE_ERB: MethodologyProfileSpec(
        profile=MethodologyProfile.OST_WITH_IRENE_ERB,
        documents=(OST_134_1044_2007_DOCUMENT, IRENE_DOCUMENT),
        uses_ost_134_1044_2007=True,
        uses_gost_sep=False,
        uses_gost_gcr=False,
    ),
    MethodologyProfile.CUSTOM: MethodologyProfileSpec(
        profile=MethodologyProfile.CUSTOM,
        documents=("custom",),
        uses_ost_134_1044_2007=False,
        uses_gost_sep=False,
        uses_gost_gcr=False,
        is_custom=True,
    ),
}


def methodology_profile_spec(profile: MethodologyProfile) -> MethodologyProfileSpec:
    """Return explicit specification for a methodology profile."""

    try:
        return METHODOLOGY_PROFILE_SPECS[profile]
    except KeyError as exc:
        msg = f"Unsupported methodology profile: {profile}"
        raise ValueError(msg) from exc


def documents_for_methodology_profile(profile: MethodologyProfile) -> tuple[str, ...]:
    """Return source documents referenced by a methodology profile."""

    return methodology_profile_spec(profile).documents


def profile_uses_gost_sep(profile: MethodologyProfile) -> bool:
    """Return True if the profile uses GOST SEP model data."""

    return methodology_profile_spec(profile).uses_gost_sep


def profile_uses_gost_gcr(profile: MethodologyProfile) -> bool:
    """Return True if the profile uses GOST GCR model data."""

    return methodology_profile_spec(profile).uses_gost_gcr


def profile_uses_ost_134_1044_2007(profile: MethodologyProfile) -> bool:
    """Return True if the profile uses OST 134-1044-2007 methodology."""

    return methodology_profile_spec(profile).uses_ost_134_1044_2007

@dataclass(frozen=True)
class MethodologySourceModelContract:
    """Source-model family contract for a methodology profile."""

    profile: MethodologyProfile
    sep_model_family: SourceModelFamily
    gcr_model_family: SourceModelFamily
    erb_model_family: SourceModelFamily

    def __post_init__(self) -> None:
        if self.profile is MethodologyProfile.CUSTOM:
            expected = SourceModelFamily.CUSTOM
            if (
                self.sep_model_family is not expected
                or self.gcr_model_family is not expected
                or self.erb_model_family is not expected
            ):
                msg = "Custom methodology profile must use custom source model families."
                raise ValueError(msg)
            return

        if self.profile is MethodologyProfile.OST_WITH_AE8_AP8_ERB:
            if self.erb_model_family is not SourceModelFamily.AE8_AP8:
                msg = "OST_WITH_AE8_AP8_ERB profile must use AE8/AP8 ERB model family."
                raise ValueError(msg)
            return

        if self.profile is MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN:
            if self.erb_model_family is not SourceModelFamily.AE8_AP8_MCILWAIN:
                raise ValueError("The McIlwain profile requires historical AE8/AP8 fields.")
            return

        if self.profile is MethodologyProfile.OST_WITH_IRENE_ERB:
            if (self.erb_model_family is not SourceModelFamily.IRENE_AE9_AP9
                    or self.sep_model_family is not SourceModelFamily.OST_134_1044_2007
                    or self.gcr_model_family is not SourceModelFamily.OST_134_1044_2007):
                raise ValueError("IRENE engineering requires OST SEP/GCR and AE9/AP9 ERB.")
            return

        if self.erb_model_family is not SourceModelFamily.OST_134_1044_2007:
            msg = "ERB model family must remain OST 134-1044-2007 for normative profiles."
            raise ValueError(msg)


METHODOLOGY_SOURCE_MODEL_CONTRACTS: dict[
    MethodologyProfile,
    MethodologySourceModelContract,
] = {
    MethodologyProfile.OST_134_1044_2007: MethodologySourceModelContract(
        profile=MethodologyProfile.OST_134_1044_2007,
        sep_model_family=SourceModelFamily.OST_134_1044_2007,
        gcr_model_family=SourceModelFamily.OST_134_1044_2007,
        erb_model_family=SourceModelFamily.OST_134_1044_2007,
    ),
    MethodologyProfile.OST_WITH_GOST_SEP: MethodologySourceModelContract(
        profile=MethodologyProfile.OST_WITH_GOST_SEP,
        sep_model_family=SourceModelFamily.GOST_SEP,
        gcr_model_family=SourceModelFamily.OST_134_1044_2007,
        erb_model_family=SourceModelFamily.OST_134_1044_2007,
    ),
    MethodologyProfile.OST_WITH_GOST_GCR: MethodologySourceModelContract(
        profile=MethodologyProfile.OST_WITH_GOST_GCR,
        sep_model_family=SourceModelFamily.OST_134_1044_2007,
        gcr_model_family=SourceModelFamily.GOST_GCR,
        erb_model_family=SourceModelFamily.OST_134_1044_2007,
    ),
    MethodologyProfile.OST_WITH_GOST_SEP_GCR: MethodologySourceModelContract(
        profile=MethodologyProfile.OST_WITH_GOST_SEP_GCR,
        sep_model_family=SourceModelFamily.GOST_SEP,
        gcr_model_family=SourceModelFamily.GOST_GCR,
        erb_model_family=SourceModelFamily.OST_134_1044_2007,
    ),
    MethodologyProfile.OST_WITH_AE8_AP8_ERB: MethodologySourceModelContract(
        profile=MethodologyProfile.OST_WITH_AE8_AP8_ERB,
        sep_model_family=SourceModelFamily.OST_134_1044_2007,
        gcr_model_family=SourceModelFamily.OST_134_1044_2007,
        erb_model_family=SourceModelFamily.AE8_AP8,
    ),
    MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN: MethodologySourceModelContract(
        profile=MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN,
        sep_model_family=SourceModelFamily.OST_134_1044_2007,
        gcr_model_family=SourceModelFamily.OST_134_1044_2007,
        erb_model_family=SourceModelFamily.AE8_AP8_MCILWAIN,
    ),
    MethodologyProfile.OST_WITH_IRENE_ERB: MethodologySourceModelContract(
        profile=MethodologyProfile.OST_WITH_IRENE_ERB,
        sep_model_family=SourceModelFamily.OST_134_1044_2007,
        gcr_model_family=SourceModelFamily.OST_134_1044_2007,
        erb_model_family=SourceModelFamily.IRENE_AE9_AP9,
    ),
    MethodologyProfile.CUSTOM: MethodologySourceModelContract(
        profile=MethodologyProfile.CUSTOM,
        sep_model_family=SourceModelFamily.CUSTOM,
        gcr_model_family=SourceModelFamily.CUSTOM,
        erb_model_family=SourceModelFamily.CUSTOM,
    ),
}


def source_model_contract_for_profile(
    profile: MethodologyProfile,
) -> MethodologySourceModelContract:
    """Return source-model family contract for a methodology profile."""

    try:
        return METHODOLOGY_SOURCE_MODEL_CONTRACTS[profile]
    except KeyError as exc:
        msg = f"Unsupported methodology profile: {profile}"
        raise ValueError(msg) from exc


def expected_source_model_family_for_profile(
    profile: MethodologyProfile,
    source: RadiationSource,
) -> SourceModelFamily:
    """Return expected source model family for a profile and radiation source."""

    contract = source_model_contract_for_profile(profile)

    if source is RadiationSource.SEP:
        return contract.sep_model_family

    if source is RadiationSource.GCR:
        return contract.gcr_model_family

    if source is RadiationSource.ERB:
        return contract.erb_model_family

    msg = f"Unsupported radiation source: {source}"
    raise ValueError(msg)


def validate_source_model_family_for_profile(
    profile: MethodologyProfile,
    source: RadiationSource,
    model_family: SourceModelFamily,
) -> None:
    """Validate source model family against a methodology profile."""

    expected_family = expected_source_model_family_for_profile(
        profile=profile,
        source=source,
    )

    if model_family is expected_family:
        return

    msg = (
        f"{source.value} model family {model_family.value} does not match "
        f"methodology profile {profile.value}. "
        f"Expected model family: {expected_family.value}."
    )
    raise ValueError(msg)

SOURCE_MODEL_FAMILIES_BY_SOURCE: dict[
    RadiationSource,
    tuple[SourceModelFamily, ...],
] = {
    RadiationSource.SEP: (
        SourceModelFamily.OST_134_1044_2007,
        SourceModelFamily.GOST_SEP,
        SourceModelFamily.CUSTOM,
    ),
    RadiationSource.GCR: (
        SourceModelFamily.OST_134_1044_2007,
        SourceModelFamily.GOST_GCR,
        SourceModelFamily.CUSTOM,
    ),
    RadiationSource.ERB: (
        SourceModelFamily.OST_134_1044_2007,
        SourceModelFamily.AE8_AP8,
        SourceModelFamily.AE8_AP8_MCILWAIN,
        SourceModelFamily.IRENE_AE9_AP9,
        SourceModelFamily.CUSTOM,
    ),
}


@dataclass(frozen=True)
class SourceModelMetadata:
    """Declared metadata for a concrete source model."""

    source: RadiationSource
    model_family: SourceModelFamily
    name: str
    document: str
    version: str = "unversioned"

    def __post_init__(self) -> None:
        if not self.name:
            msg = "Source model name must not be empty."
            raise ValueError(msg)

        if not self.document:
            msg = "Source model document must not be empty."
            raise ValueError(msg)

        if not self.version:
            msg = "Source model version must not be empty."
            raise ValueError(msg)

        validate_source_model_family_allowed_for_source(
            source=self.source,
            model_family=self.model_family,
        )


def allowed_source_model_families_for_source(
    source: RadiationSource,
) -> tuple[SourceModelFamily, ...]:
    """Return source model families allowed for a radiation source."""

    try:
        return SOURCE_MODEL_FAMILIES_BY_SOURCE[source]
    except KeyError as exc:
        msg = f"Unsupported radiation source: {source}"
        raise ValueError(msg) from exc


def validate_source_model_family_allowed_for_source(
    source: RadiationSource,
    model_family: SourceModelFamily,
) -> None:
    """Validate that a source model family is meaningful for a source."""

    if model_family in allowed_source_model_families_for_source(source):
        return

    allowed_values = ", ".join(
        family.value for family in allowed_source_model_families_for_source(source)
    )
    msg = (
        f"{source.value} model family {model_family.value} is not allowed. "
        f"Allowed families: {allowed_values}."
    )
    raise ValueError(msg)


def validate_source_model_metadata(metadata: SourceModelMetadata) -> None:
    """Validate declared source model metadata."""

    validate_source_model_family_allowed_for_source(
        source=metadata.source,
        model_family=metadata.model_family,
    )


def validate_source_model_metadata_for_profile(
    metadata: SourceModelMetadata,
    profile: MethodologyProfile,
) -> None:
    """Validate source model metadata against a methodology profile."""

    validate_source_model_metadata(metadata)
    validate_source_model_family_for_profile(
        profile=profile,
        source=metadata.source,
        model_family=metadata.model_family,
    )
