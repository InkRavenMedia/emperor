"""Translation attention defaults shared by dense and expert packages."""

from collections.abc import MutableMapping
from typing import Any, Final, Literal, Protocol, TypeVar, cast, overload

import torch

from emperor.attention import (
    AttentionSourceMemoryConfig,
    AttentionVariants,
    IndependentAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
)
from emperor.config import ConfigBase
from emperor.experts import SparseTopKMixtureOfExpertsConfig
from models._attention_options import (
    AttentionPathOptions,
    Variant,
    reject_disabled_attention_grouping,
)
from models._attention_selection import (
    attention_family,
    select_attention,
    select_cross_attention,
)
from models._attention_settings import replace_option_paths
from models._attention_source_memory import scoped_source_memory_updates
from models._flat_updates import pop_prefixed_updates
from models.transformer._submodule import PathSettings

_Path = TypeVar("_Path", bound=AttentionPathOptions)


def resolve_attention_options(
    values: MutableMapping[str, Any],
    field_map: dict[str, tuple[str, ...]],
    encoder: _Path,
    decoder_self: _Path,
    decoder_cross: _Path,
) -> tuple[_Path, _Path, _Path]:
    """Apply shared options to live paths and retain explicit scoped conflicts."""
    shared = pop_prefixed_updates(values, "attn_", field_map)
    encoder = values.pop("encoder_attention_options", encoder)
    decoder_self = values.pop("decoder_self_attention_options", decoder_self)
    decoder_cross = values.pop("decoder_cross_attention_options", decoder_cross)
    encoder_enabled = values.pop("encoder_attn_enabled_flag", encoder.enabled_flag)
    decoder_enabled = values.pop(
        "decoder_self_attn_enabled_flag", decoder_self.enabled_flag
    )

    def resolve(path: _Path, prefix: str, enabled: bool | None = None) -> _Path:
        updates = shared
        if prefix == "decoder_cross_attn_":
            updates = {
                key: value
                for key, value in shared.items()
                if not key.startswith("source_memory_") and key != "window_radius"
            }
        elif not enabled:
            reject_disabled_attention_grouping(
                values, prefix, f"{prefix}adaptive_", f"{prefix}expert_adaptive_"
            )
            # Stack dimensions can also supply residual defaults. Templates belong
            # to the live paths. Only a live self path can consume source memory.
            updates = {
                key: value
                for key, value in shared.items()
                if field_map[key][0] == "stack_options"
                or (
                    key.startswith("source_memory_")
                    and not (encoder_enabled or decoder_enabled)
                )
            }
        scoped = scoped_source_memory_updates(
            pop_prefixed_updates(values, prefix, field_map)
        )
        paths = {field_map[key]: value for key, value in (updates | scoped).items()}
        if prefix != "decoder_cross_attn_":
            paths[("enabled_flag",)] = enabled
        return replace_option_paths(path, paths)

    return (
        resolve(encoder, "encoder_attn_", encoder_enabled),
        resolve(decoder_self, "decoder_self_attn_", decoder_enabled),
        resolve(decoder_cross, "decoder_cross_attn_"),
    )


class _AttentionControls(PathSettings[object, object], Protocol):
    enabled_flag: Final[object]


def attention_enabled(name: str, options: _AttentionControls) -> bool:
    if not isinstance(options.enabled_flag, bool):
        raise TypeError(f"{name}_enabled_flag must be a bool.")
    if options.enabled_flag:
        return True
    if name == "decoder_cross_attn":
        raise ValueError("Decoder cross-attention cannot be disabled.")
    layer = options.layer_controller_options
    recurrent = options.recurrent_controller_options
    for key, active in (
        ("stack_gate_flag", layer.stack_gate_flag),
        ("stack_halting_flag", layer.stack_halting_flag),
        ("memory_flag", options.dynamic_memory_options.memory_flag),
        ("recurrent_flag", recurrent.recurrent_flag),
        ("recurrent_stack_gate_flag", recurrent.recurrent_stack_gate_flag),
        ("recurrent_stack_halting_flag", recurrent.recurrent_stack_halting_flag),
    ):
        if active:
            raise ValueError(f"{name}_{key} requires enabled attention.")
    return False


class _Runtime(Protocol):
    batch_size: Final[int]
    model_dim: Final[int]
    dropout_probability: Final[float]


class _Attention(Protocol):
    num_heads: Final[int]
    zero_attention_flag: Final[bool]
    add_key_value_bias_flag: Final[bool]
    source_memory_flag: Final[bool]


def use_sparse_attention(
    options: AttentionPathOptions,
    self_attention: bool,
    use_kv_expert_models: bool | None,
) -> bool:
    family = attention_family(options, SparseTopKAttentionConfig)
    if family is SparseTopKAttentionConfig:
        return True
    if self_attention and use_kv_expert_models:
        raise ValueError(f"{family.__name__} cannot use expert key/value projections.")
    return False


@overload
def translation_attention(
    runtime: _Runtime,
    options: _Attention,
    *,
    target_length: int,
    source_length: int,
    causal: bool,
    self_attention: Literal[True],
    projection: ConfigBase | None,
    source_memory: AttentionSourceMemoryConfig | None,
    experts: SparseTopKMixtureOfExpertsConfig | None = None,
    use_kv_expert_models: bool = False,
) -> AttentionVariants.SelfProcessing: ...


@overload
def translation_attention(
    runtime: _Runtime,
    options: _Attention,
    *,
    target_length: int,
    source_length: int,
    causal: bool,
    self_attention: Literal[False],
    projection: ConfigBase | None,
    source_memory: AttentionSourceMemoryConfig | None,
    experts: SparseTopKMixtureOfExpertsConfig | None = None,
    use_kv_expert_models: bool = False,
) -> AttentionVariants.Cross: ...


def translation_attention(
    runtime: _Runtime,
    options: _Attention,
    *,
    target_length: int,
    source_length: int,
    causal: bool,
    self_attention: bool,
    projection: ConfigBase | None,
    source_memory: AttentionSourceMemoryConfig | None,
    experts: SparseTopKMixtureOfExpertsConfig | None = None,
    use_kv_expert_models: bool = False,
) -> Variant:
    common: dict[str, Any] = dict(
        batch_size=runtime.batch_size,
        num_heads=options.num_heads,
        embedding_dim=runtime.model_dim,
        query_key_projection_dim=runtime.model_dim,
        value_projection_dim=runtime.model_dim,
        target_sequence_length=target_length,
        source_sequence_length=source_length,
        target_dtype=torch.float32,
        dropout_probability=runtime.dropout_probability,
        zero_attention_flag=options.zero_attention_flag,
        causal_attention_mask_flag=causal,
        add_key_value_bias_flag=options.add_key_value_bias_flag,
        projection_model_config=projection,
        source_memory_flag=options.source_memory_flag,
        source_memory_config=source_memory,
    )
    selection = cast(AttentionPathOptions, options)
    if experts is not None:
        sparse = SparseTopKAttentionConfig(
            batch_first_flag=True,
            experts_config=experts,
            use_kv_expert_models_flag=use_kv_expert_models,
            **common,
        )
        if self_attention:
            return select_attention(sparse, selection)
        return select_cross_attention(sparse, selection)
    if self_attention:
        default = SelfAttentionConfig(
            batch_first_flag=True,
            average_attention_weights_flag=True,
            return_attention_weights_flag=False,
            projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
            **common,
        )
        return select_attention(default, selection)
    cross = IndependentAttentionConfig(batch_first_flag=True, **common)
    return select_cross_attention(cross, selection)
