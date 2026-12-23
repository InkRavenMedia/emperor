from operator import getitem
from typing import Annotated, Any, cast, get_type_hints

from emperor.config import ModelConfig
from emperor.experiments import ImageClassificationReconstructionObjective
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


def declare_vit_image_task_defaults(namespace: dict[str, Any]) -> None:
    """Keep the joint readouts independent of the selected ViT encoder."""
    masked = Section(("Masked Image Pretraining",))
    joint = Section(("Image Classification and Reconstruction",))
    objective = ImageClassificationReconstructionObjective
    annotations = namespace["__annotations__"]
    namespace["MASK_RATIO"] = MaskedImageModelConfig.mask_ratio
    annotations["MASK_RATIO"] = Annotated[float, masked]
    namespace["MASK_BLOCK_SIZE"] = MaskedImageModelConfig.mask_block_size
    annotations["MASK_BLOCK_SIZE"] = Annotated[int, masked]
    declare_reconstruction_head_defaults(namespace, masked)
    for key, annotation, default in (
        ("OBJECTIVE", objective, objective.BOTH),
        ("CLASSIFIER_HEAD_OPTION", ImageHeadOptions, ImageHeadOptions.LINEAR),
        ("CLASSIFIER_HEAD_BANK_SIZE", int, 12),
        ("RECONSTRUCTION_LOSS_WEIGHT", float, 1.0),
    ):
        namespace[key] = default
        annotations[key] = getitem(cast(Any, Annotated), (annotation, joint))
    reconstruction = {"OBJECTIVE": (objective.RECONSTRUCTION, objective.BOTH)}
    namespace["CONFIG_FIELD_APPLICABILITY"].update(
        {
            "CLASSIFIER_HEAD_OPTION": {
                "OBJECTIVE": (objective.CLASSIFICATION, objective.BOTH),
            },
            "CLASSIFIER_HEAD_BANK_SIZE": {
                "CLASSIFIER_HEAD_OPTION": (ImageHeadOptions.ADAPTIVE_LINEAR,),
            },
            "MASK_RATIO": reconstruction,
            "MASK_BLOCK_SIZE": reconstruction,
            "RECONSTRUCTION_HEAD_OPTION": reconstruction,
            "RECONSTRUCTION_LOSS_WEIGHT": {"OBJECTIVE": (objective.BOTH,)},
        }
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
