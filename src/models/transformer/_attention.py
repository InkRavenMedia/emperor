"""Translation attention defaults shared by dense and expert packages."""

from typing import Any, Final, Literal, Protocol, cast, overload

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
from models._attention_options import AttentionPathOptions, Variant
from models._attention_selection import (
    attention_family,
    select_attention,
    select_cross_attention,
)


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
