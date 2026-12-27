"""Bind a typed attention template to the surrounding model's geometry."""

from copy import deepcopy
from dataclasses import fields
from typing import Any, cast, get_args

from emperor.attention import (
    AttentionVariants,
    DifferentialAttentionConfig,
    LearnedTokenMixerConfig,
    LinearAttentionConfig,
    MixerAttentionConfig,
    MultiHeadAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SoftMixtureAttentionConfig,
    SparseTopKAttentionConfig,
    SynthesizerAttentionConfig,
    SynthesizerModeOptions,
)
from emperor.experts import MixtureOfExpertsModelConfig
from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
from emperor.transformer import TransformerDecoderLayer
from models._attention_options import SELECTION_FIELDS, AttentionPathOptions, Variant


def attention_family(
    options: AttentionPathOptions, default: type[Variant]
) -> type[Variant]:
    choice = options.attention_option
    template = options.variant_config
    if template is None:
        return default if choice is None else choice
    if choice is not None and type(template) is not choice:
        raise ValueError(
            "attn_variant_config must match the selected attention_option."
        )
    return type(template)


def _geometry(
    default: MultiHeadAttentionConfig,
    available: set[str],
    explicit: dict[str, Any],
) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    geometry = {
        "batch_size": default.batch_size,
        "embedding_dim": default.embedding_dim,
        "batch_first_flag": True,
        "target_sequence_length": default.target_sequence_length,
        "source_sequence_length": default.source_sequence_length,
        "sequence_length": default.target_sequence_length,
        "causal_attention_mask_flag": default.causal_attention_mask_flag,
        "target_dtype": default.target_dtype,
        "num_heads": default.num_heads,
    }
    for key, value in geometry.items():
        if key in available:
            if key in explicit and (
                type(explicit[key]) is not type(value) or explicit[key] != value
            ):
                raise ValueError(
                    f"{key} in attn_variant_config conflicts with the model's {key}."
                )
            resolved[key] = value
    return resolved


def _projection_defaults(
    default: MultiHeadAttentionConfig,
    family: type[Variant],
    available: set[str],
    explicit: dict[str, Any],
) -> dict[str, Any]:
    resolved = {
        item.name: getattr(default, item.name)
        for item in fields(default)
        if item.name in available
    }
    if family is SelfAttentionConfig and not isinstance(default, SelfAttentionConfig):
        resolved.update(
            projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
            average_attention_weights_flag=False,
            return_attention_weights_flag=False,
        )
    if family is SynthesizerAttentionConfig:
        resolved["average_attention_weights_flag"] = False
        if explicit.get("mode") is not SynthesizerModeOptions.QUERY_CONDITIONED:
            resolved["query_key_projection_dim"] = 0
    if issubclass(family, (DifferentialAttentionConfig, LinearAttentionConfig)):
        resolved["dropout_probability"] = 0.0
    return resolved


def _fill_template(
    default: MultiHeadAttentionConfig,
    family: type[Variant],
    options: AttentionPathOptions,
) -> Variant:
    # Parent dimensions and the causal contract cannot be changed by a template.
    template = options.variant_config
    explicit = (
        {}
        if template is None
        else {
            item.name: deepcopy(value)
            for item in fields(template)
            if (value := getattr(template, item.name)) is not None
        }
    )
    for flag in (
        "source_memory_flag",
        "add_key_value_bias_flag",
        "zero_attention_flag",
        "use_kv_expert_models_flag",
    ):
        if flag in explicit and explicit[flag] is not getattr(default, flag, None):
            raise ValueError(
                f"attn_variant_config.{flag} conflicts with the package {flag}."
            )
    if "source_memory_config" in explicit:
        if not default.source_memory_flag:
            raise ValueError(
                "attn_variant_config.source_memory_config requires the package source_memory_flag."
            )
        if explicit["source_memory_config"] != default.source_memory_config:
            raise ValueError(
                "Conflicting source_memory_config. Configure source memory on the package path."
            )
    available = {item.name for item in fields(family)}
    resolved = _geometry(default, available, explicit)
    if issubclass(family, MultiHeadAttentionConfig):
        resolved.update(_projection_defaults(default, family, available, explicit))
    else:
        if default.add_key_value_bias_flag or default.zero_attention_flag:
            raise ValueError("Token mixers cannot use synthetic attention sources.")
        if default.source_memory_flag and "source_memory_config" not in available:
            raise ValueError(f"{family.__name__} cannot use attention source memory.")
        if family is MixerAttentionConfig:
            resolved["mixing_model_config"] = default.projection_model_config
            resolved["source_memory_config"] = default.source_memory_config
        elif "projection_model_config" in available:
            resolved["projection_model_config"] = default.projection_model_config
    resolved.update(explicit)
    for name in SELECTION_FIELDS:
        if name in ("attention_option", "variant_config"):
            continue
        value = getattr(options, name)
        if value is None:
            continue
        key = "dropout_probability" if name == "weight_dropout_probability" else name
        if key not in available:
            if key == "dropout_probability" and value == 0.0:
                continue
            raise ValueError(f"attn_{name} is unused by {family.__name__}.")
        resolved[key] = deepcopy(value)
    return family(**resolved)


def _validate_projection_controls(
    default: MultiHeadAttentionConfig,
    selected: Variant,
) -> None:
    """An enabled stack controller needs at least one consumer of the package stack."""
    stack = default.projection_model_config
    if stack is None:
        return
    if isinstance(selected, (MultiHeadAttentionConfig, LearnedTokenMixerConfig)):
        if any(template is stack for template in selected.projection_roots().values()):
            return
    elif (
        isinstance(selected, MixerAttentionConfig)
        and selected.mixing_model_config is stack
    ):
        return
    if isinstance(stack, MixtureOfExpertsModelConfig):
        stack = stack.stack_config
    if isinstance(stack, RecurrentCompositionConfig):
        raise ValueError(
            f"recurrent_flag is unused by {type(selected).__name__} without the package projection stack."
        )
    if isinstance(stack, LayerStackConfig):
        for name, flag in (
            ("gate_config", "stack_gate_flag"),
            ("halting_config", "stack_halting_flag"),
            ("memory_config", "memory_flag"),
        ):
            if (
                getattr(stack, "shared_" + name) is not None
                or getattr(stack.layer_config, name, None) is not None
            ):
                raise ValueError(
                    f"{flag} is unused by {type(selected).__name__} without the package projection stack."
                )


def _select(default: Variant, options: AttentionPathOptions, *, cross: bool) -> Variant:
    # Expert presets already choose a mixture class before this adapter.
    # A legacy selection alone keeps the original build and validation order.
    legacy_choice = options.attention_option is None or (
        isinstance(default, (SparseTopKAttentionConfig, SoftMixtureAttentionConfig))
        and options.attention_option is type(default)
    )
    if legacy_choice and all(
        getattr(options, name) is None
        for name in SELECTION_FIELDS
        if name != "attention_option"
    ):
        if cross and isinstance(default, SparseTopKAttentionConfig):
            TransformerDecoderLayer.VALIDATOR.validate_cross_attention_config(
                default, causal_queries=True
            )
        return default
    if not isinstance(default, MultiHeadAttentionConfig):
        raise TypeError("Expected a projected package attention default.")
    family = attention_family(options, type(default))
    if cross:
        if family not in get_args(AttentionVariants.Cross):
            raise ValueError(
                f"attention_option {family!r} cannot be used for cross-attention."
            )
    else:
        allowed = (
            AttentionVariants.Causal
            if default.causal_attention_mask_flag
            else AttentionVariants.Bidirectional
        )
        if family not in get_args(allowed):
            raise ValueError(
                f"attention_option {family!r} is incompatible with causal_attention_mask_flag={default.causal_attention_mask_flag}."
            )
    if (
        issubclass(family, (SparseTopKAttentionConfig, SoftMixtureAttentionConfig))
        and type(default) is not family
    ):
        raise ValueError(
            "Mixture attention requires a matching expert package and routing settings."
        )
    selected = _fill_template(default, family, options)
    validator = TransformerDecoderLayer.VALIDATOR
    validator.validate_attention_template(selected)
    _validate_projection_controls(default, selected)
    if cross:
        validator.validate_cross_attention_config(selected, causal_queries=True)
        if isinstance(selected, SynthesizerAttentionConfig) and selected.query_offset:
            raise ValueError(
                "Translation cross-attention requires query_offset=0 to retain the full decoder capacity."
            )
    else:
        validator.validate_aligned_positions(
            cast(AttentionVariants.SelfProcessing, selected)
        )
    return selected


def select_attention(
    default: AttentionVariants.SelfProcessing,
    options: AttentionPathOptions,
) -> AttentionVariants.SelfProcessing:
    """Keep the original builder's defaults for unchanged package configurations."""
    return cast(
        AttentionVariants.SelfProcessing, _select(default, options, cross=False)
    )


def select_cross_attention(
    default: AttentionVariants.Cross,
    options: AttentionPathOptions,
) -> AttentionVariants.Cross:
    return cast(AttentionVariants.Cross, _select(default, options, cross=True))
