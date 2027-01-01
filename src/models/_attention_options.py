"""Configuration fields shared by package attention paths and their runtime adapters."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from operator import getitem
from types import ModuleType
from typing import Annotated, Any, Protocol, Union, cast, get_args, get_type_hints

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
from emperor.transformer import DisabledSelfAttentionConfig
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import recurrent_config_types
from models._attention_source_memory import (
    SOURCE_MEMORY_FIELDS,
    AttentionSourceMemoryOptions,
)
from models._learned_grouping import GROUPING_FIELDS

Variant = AttentionVariants.SelfProcessing | AttentionVariants.Cross
Projection = (
    LayerStackConfig
    | RecurrentCompositionConfig
    | LinearLayerConfig
    | MixtureOfExpertsModelConfig
)


@dataclass(frozen=True, kw_only=True)
class AttentionPathOptions(AttentionSourceMemoryOptions):
    enabled_flag: bool = True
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
    if item.name != "enabled_flag" and item.name not in SOURCE_MEMORY_FIELDS
)
FLAT_FIELDS = {
    name if name == "attention_option" else f"attn_{name}": name
    for name in ("enabled_flag", *SOURCE_MEMORY_FIELDS, *SELECTION_FIELDS)
}


class _ProjectionControls(Protocol):
    @property
    def attention_projection_layer_controller_options(self) -> object: ...

    @property
    def attention_projection_dynamic_memory_options(self) -> object: ...

    @property
    def attention_projection_recurrent_controller_options(self) -> object: ...


def reject_disabled_attention_grouping(
    values: Mapping[str, object], *prefixes: str
) -> None:
    """Check only explicit path settings before shared grouping is inherited."""
    for prefix in prefixes:
        for field in GROUPING_FIELDS:
            key = prefix + field
            if values.get(key) is not None:
                raise ValueError(f"{key} requires enabled attention.")


def disabled_self_attention(
    options: AttentionPathOptions,
    *,
    causal: bool,
    expert_kv: bool = False,
    projection_controls: _ProjectionControls | None = None,
) -> DisabledSelfAttentionConfig | None:
    """Resolve the path before constructing projections, memory or expert routers."""
    if not isinstance(cast(object, options.enabled_flag), bool):
        raise TypeError("attn_enabled_flag must be a boolean.")
    if options.enabled_flag:
        return None
    if expert_kv:
        raise ValueError(
            "expert_attention_use_kv_expert_models_flag requires enabled attention."
        )
    for name in (
        "source_memory_flag",
        "add_key_value_bias_flag",
        "zero_attention_flag",
    ):
        if getattr(options, name, False):
            raise ValueError(f"{name} requires enabled attention.")
    for name in (*SOURCE_MEMORY_FIELDS, *SELECTION_FIELDS, "attention_soft_moe_config"):
        if name.endswith("_config") and getattr(options, name, None) is not None:
            raise ValueError(f"{name} requires enabled attention.")
    if projection_controls is not None:
        layer = projection_controls.attention_projection_layer_controller_options
        memory = projection_controls.attention_projection_dynamic_memory_options
        recurrent = (
            projection_controls.attention_projection_recurrent_controller_options
        )
        for owner, name in (
            (layer, "stack_gate_flag"),
            (layer, "stack_halting_flag"),
            (memory, "memory_flag"),
            (recurrent, "recurrent_flag"),
            (recurrent, "recurrent_stack_gate_flag"),
            (recurrent, "recurrent_stack_halting_flag"),
        ):
            if getattr(owner, name, False):
                raise ValueError(f"attn_{name} requires enabled attention.")
    return DisabledSelfAttentionConfig(
        batch_first_flag=True, causal_attention_mask_flag=causal
    )


_TRANSLATION_SELF_PATHS = ("ENCODER_ATTN", "DECODER_SELF_ATTN")


PATH_FIELDS = {
    "option" if name == "attention_option" else name: (name,)
    for name in SELECTION_FIELDS
}


def path_defaults(config: ModuleType, prefix: str) -> dict[str, Any]:
    defaults = {
        name: getattr(config, f"{prefix}_{key.upper()}")
        for key, (name,) in PATH_FIELDS.items()
        if prefix != "DECODER_CROSS_ATTN" or key != "window_radius"
    }
    if prefix in _TRANSLATION_SELF_PATHS:
        defaults["enabled_flag"] = getattr(config, f"{prefix}_ENABLED_FLAG")
    return defaults


def attention_defaults(config: ModuleType) -> dict[str, Any]:
    return {name: getattr(config, key.upper()) for key, name in FLAT_FIELDS.items()}


def _declare_path(
    namespace: dict[str, Any],
    prefix: str,
    variants: tuple[type[Variant], ...],
    *,
    expert: bool,
    selector: str | None = None,
    title: str,
) -> None:
    annotations = namespace["__annotations__"]
    objects = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
    section = Section((title, "Attention mechanism"))
    if selector == "ATTENTION_OPTION" or prefix in _TRANSLATION_SELF_PATHS:
        key = f"{prefix}_ENABLED_FLAG"
        namespace.setdefault(key, True)
        annotations[key] = Annotated[bool, section]
    choices = tuple(
        choice
        for choice in variants
        if expert
        or choice not in (SparseTopKAttentionConfig, SoftMixtureAttentionConfig)
    )
    for choice in choices:
        namespace[choice.__name__] = choice
    types = get_type_hints(AttentionPathOptions)
    for name in SELECTION_FIELDS:
        if prefix == "DECODER_CROSS_ATTN" and name == "window_radius":
            continue
        key = f"{prefix}_{name.upper()}"
        if name == "attention_option":
            key = selector or f"{prefix}_OPTION"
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
    if "TOKEN_MIXER_SOURCE_MEMORY_FLAG" in namespace:
        _declare_path(
            namespace,
            "TOKEN_MIXER",
            get_args(AttentionVariants.Bidirectional),
            expert=False,
            title="Token Mixer Options",
        )
        namespace["TOKEN_MIXER_NUM_HEADS"] = None
        namespace["__annotations__"]["TOKEN_MIXER_NUM_HEADS"] = Annotated[
            int | None, Section(("Token Mixer Options", "Attention mechanism"))
        ]
        return
    if "ENCODER_ATTN_NUM_HEADS" in namespace:
        _declare_translation_paths(namespace)
        return
    if "ATTN_NUM_HEADS" not in namespace:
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
        get_args(variants),
        selector="ATTENTION_OPTION",
        expert="ATTENTION_SOFT_MOE_CONFIG" in namespace,
        title="Attention Options",
    )


def _declare_translation_paths(namespace: dict[str, Any]) -> None:
    encoder = get_args(AttentionVariants.Bidirectional)
    decoder = get_args(AttentionVariants.Causal)
    cross = get_args(AttentionVariants.Cross)
    shared = tuple(
        option for option in encoder if option in decoder and option in cross
    )
    for prefix, choices, title in (
        ("ATTN", shared, "Shared attention"),
        ("ENCODER_ATTN", encoder, "Encoder attention"),
        ("DECODER_SELF_ATTN", decoder, "Decoder self-attention"),
        ("DECODER_CROSS_ATTN", cross, "Decoder cross-attention"),
    ):
        _declare_path(
            namespace,
            prefix,
            tuple(
                choice for choice in choices if choice is not SoftMixtureAttentionConfig
            ),
            expert="EXPERT_ATTENTION_USE_KV_EXPERT_MODELS_FLAG" in namespace,
            title=title,
        )
