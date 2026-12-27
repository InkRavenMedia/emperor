"""Bind a typed attention template to the surrounding model's geometry."""

from copy import deepcopy
from dataclasses import fields
from typing import Any, cast

from emperor.attention import (
    AttentionVariants,
    DifferentialAttentionConfig,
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
from models._attention_options import SELECTION_FIELDS, AttentionPathOptions, Variant


def _family(options: AttentionPathOptions, default: type[Variant]) -> type[Variant]:
    choice = options.attention_option
    template = options.variant_config
    if template is None:
        return choice or default
    if choice is not None and type(template) is not choice:
        raise ValueError(
            "attn_variant_config must match the selected attention_option."
        )
    return type(template)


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
    projected = issubclass(family, MultiHeadAttentionConfig)
    available = {item.name for item in fields(family)}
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
    resolved: dict[str, Any] = {}
    for key, value in geometry.items():
        if key in available:
            if key in explicit and (
                type(explicit[key]) is not type(value) or explicit[key] != value
            ):
                raise ValueError(
                    f"{key} in attn_variant_config conflicts with the model's {key}."
                )
            resolved[key] = value
    if projected:
        resolved.update(
            {
                item.name: getattr(default, item.name)
                for item in fields(default)
                if item.name in available
            }
        )
        if family is SelfAttentionConfig and not isinstance(
            default, SelfAttentionConfig
        ):
            resolved.update(
                projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
                average_attention_weights_flag=False,
                return_attention_weights_flag=False,
            )
        if (
            family is SynthesizerAttentionConfig
            and explicit.get("mode") is not SynthesizerModeOptions.QUERY_CONDITIONED
        ):
            resolved["query_key_projection_dim"] = 0
        if issubclass(family, (DifferentialAttentionConfig, LinearAttentionConfig)):
            resolved["dropout_probability"] = 0.0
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


def select_attention(
    default: AttentionVariants.SelfProcessing,
    options: AttentionPathOptions,
) -> AttentionVariants.SelfProcessing:
    """Keep the original builder's defaults for unchanged package configurations."""
    if type(default) is options.attention_option or options.attention_option is None:
        if all(
            getattr(options, name) is None
            for name in SELECTION_FIELDS
            if name != "attention_option"
        ):
            return default
    assert isinstance(default, MultiHeadAttentionConfig)
    family = _family(options, type(default))
    allowed = (
        AttentionVariants.Causal
        if default.causal_attention_mask_flag
        else AttentionVariants.Bidirectional
    )
    if not isinstance(cast(object, family), type) or not issubclass(family, allowed):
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
    return cast(
        AttentionVariants.SelfProcessing, _fill_template(default, family, options)
    )
