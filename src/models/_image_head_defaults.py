from operator import getitem
from typing import Annotated, Any, cast, get_type_hints

from emperor.config import ModelConfig
from emperor.experiments.classifier import (
    MIXED_IMAGE_HEAD_FIELDS,
    RECONSTRUCTION_HEAD_FIELDS,
    ImageHeadOptions,
    MaskedImageModelConfig,
    MixedImageClassifierConfig,
)
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import adaptive_config_types


def declare_reconstruction_head_defaults(
    namespace: dict[str, Any], section: Section
) -> None:
    _declare_head_defaults(
        namespace,
        section,
        MaskedImageModelConfig,
        RECONSTRUCTION_HEAD_FIELDS,
        "RECONSTRUCTION_HEAD_OPTION",
    )


def declare_mixed_image_head_defaults(
    namespace: dict[str, Any], section: Section
) -> None:
    _declare_head_defaults(
        namespace,
        section,
        MixedImageClassifierConfig,
        MIXED_IMAGE_HEAD_FIELDS,
        "MIXED_IMAGE_HEAD_OPTION",
    )


def _declare_head_defaults(
    namespace: dict[str, Any],
    section: Section,
    config_type: type[ModelConfig],
    fields: tuple[str, ...],
    option_field: str,
) -> None:
    hints = get_type_hints(config_type)
    annotations = namespace["__annotations__"]
    applicability = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    for field in fields:
        key = field.upper()
        namespace[key] = getattr(config_type, field)
        annotations[key] = getitem(cast(Any, Annotated), (hints[field], section))
        if key != option_field:
            applicability[key] = {option_field: (ImageHeadOptions.ADAPTIVE_LINEAR,)}
        if key.endswith("_ADAPTIVE_CONFIG"):
            object_types = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
            object_types[key] = adaptive_config_types()
