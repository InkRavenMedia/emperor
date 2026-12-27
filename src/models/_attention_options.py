"""Configuration fields shared by package attention paths and their runtime adapters."""

from dataclasses import dataclass, fields
from operator import getitem
from types import ModuleType
from typing import Annotated, Any, Union, cast, get_args, get_type_hints

from emperor.attention import (
    AttentionNormalizerOptions,
    AttentionScoreOptions,
    AttentionVariants,
    SelfAttentionProjectionStrategy,
    SoftMixtureAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.experts import MixtureOfExpertsModelConfig
from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
from emperor.linears import LinearLayerConfig
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import recurrent_config_types
from models._attention_source_memory import (
    SOURCE_MEMORY_FIELDS,
    AttentionSourceMemoryOptions,
)

Variant = AttentionVariants.SelfProcessing | AttentionVariants.Cross
Projection = (
    LayerStackConfig
    | RecurrentCompositionConfig
    | LinearLayerConfig
    | MixtureOfExpertsModelConfig
)


@dataclass(frozen=True, kw_only=True)
class AttentionPathOptions(AttentionSourceMemoryOptions):
    attention_option: type[Variant] | None = None
    variant_config: Variant | None = None
    weight_dropout_probability: float | None = None
    projection_model_config: Projection | None = None
    query_model_config: Projection | None = None
    key_model_config: Projection | None = None
    value_model_config: Projection | None = None
    output_model_config: Projection | None = None
    projection_strategy: SelfAttentionProjectionStrategy | None = None
    score_mode: AttentionScoreOptions | None = None
    normalizer: AttentionNormalizerOptions | None = None
    window_radius: int | None = None
    num_key_value_heads: int | None = None


SELECTION_FIELDS = tuple(
    item.name
    for item in fields(AttentionPathOptions)
    if item.name not in SOURCE_MEMORY_FIELDS
)
FLAT_FIELDS = {
    name if name == "attention_option" else f"attn_{name}": name
    for name in (*SOURCE_MEMORY_FIELDS, *SELECTION_FIELDS)
}


def attention_defaults(config: ModuleType) -> dict[str, Any]:
    return {name: getattr(config, key.upper()) for key, name in FLAT_FIELDS.items()}


def _declare_path(
    namespace: dict[str, Any],
    prefix: str,
    variants: object,
    *,
    expert: bool,
    title: str,
) -> None:
    annotations = namespace["__annotations__"]
    objects = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
    section = Section((title, "Attention mechanism"))
    choices = tuple(
        choice
        for choice in get_args(variants)
        if expert
        or choice not in (SparseTopKAttentionConfig, SoftMixtureAttentionConfig)
    )
    for choice in choices:
        namespace[choice.__name__] = choice
    types = get_type_hints(AttentionPathOptions)
    for name in SELECTION_FIELDS:
        key = f"{prefix}_{name.upper()}"
        if name == "attention_option":
            key = "ATTENTION_OPTION" if prefix == "ATTN" else f"{prefix}_OPTION"
            # Package discovery and CLI parsing consume unions of type[T].
            kind = getitem(
                cast(Any, Union),
                tuple(getitem(cast(Any, type), choice) for choice in choices),
            )
            if namespace.get(key) is None:
                kind = kind | None
        elif name == "variant_config":
            kind = getitem(cast(Any, Union), choices) | None
        else:
            kind = types[name]
        namespace.setdefault(key, None)
        annotations[key] = getitem(cast(Any, Annotated), (kind, section))
        if name.endswith("_config"):
            objects[key] = recurrent_config_types()


def declare_attention_defaults(namespace: dict[str, Any]) -> None:
    if "ATTN_NUM_HEADS" not in namespace or "ENCODER_ATTN_NUM_HEADS" in namespace:
        return
    if "CAUSAL_ATTENTION_MASK_FLAG" in namespace:
        variants = AttentionVariants.SelfProcessing
    elif "IMAGE_PATCH_SIZE" in namespace:
        variants = AttentionVariants.Bidirectional
    else:
        variants = AttentionVariants.Causal
    _declare_path(
        namespace,
        "ATTN",
        variants,
        expert="ATTENTION_SOFT_MOE_CONFIG" in namespace,
        title="Attention Options",
    )
