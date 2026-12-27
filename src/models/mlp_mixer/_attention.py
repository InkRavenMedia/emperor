"""Select the token block without changing the MLP-Mixer channel block."""

from dataclasses import dataclass, fields, replace
from typing import cast

import torch

from emperor.attention import (
    AttentionNormalizerOptions,
    AttentionScoreOptions,
    AttentionSourceMemoryConfig,
    AttentionVariants,
    MixerAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
)
from emperor.memory import DynamicMemoryConfig
from models._attention_options import PATH_FIELDS, AttentionPathOptions, Projection
from models._attention_selection import attention_family, select_attention


@dataclass(frozen=True, kw_only=True)
class TokenMixerOptions:
    token_mixer_option: type[AttentionVariants.Bidirectional] | None = None
    token_mixer_variant_config: AttentionVariants.Bidirectional | None = None
    token_mixer_num_heads: int | None = None
    token_mixer_weight_dropout_probability: float | None = None
    token_mixer_projection_model_config: Projection | None = None
    token_mixer_query_model_config: Projection | None = None
    token_mixer_key_model_config: Projection | None = None
    token_mixer_value_model_config: Projection | None = None
    token_mixer_output_model_config: Projection | None = None
    token_mixer_projection_strategy: SelfAttentionProjectionStrategy | None = None
    token_mixer_score_mode: AttentionScoreOptions | None = None
    token_mixer_normalizer: AttentionNormalizerOptions | None = None
    token_mixer_window_radius: int | None = None
    token_mixer_num_key_value_heads: int | None = None

    def select_token_mixer(
        self, default: MixerAttentionConfig, batch_size: int, *, soft_routing: bool
    ) -> AttentionVariants.SelfProcessing:
        values = {
            name: value
            for key, (name,) in PATH_FIELDS.items()
            if (value := getattr(self, f"token_mixer_{key}")) is not None
        }
        heads = self.token_mixer_num_heads
        if not values and heads is None:
            return default
        options = AttentionPathOptions(**values)
        family = attention_family(options, MixerAttentionConfig)
        if soft_routing and (
            family is not MixerAttentionConfig
            or (
                isinstance(options.variant_config, MixerAttentionConfig)
                and options.variant_config.mixing_model_config is not None
            )
        ):
            raise ValueError(
                "token_mixer_soft_moe_config requires the package's token-axis MixerAttentionConfig stack."
            )
        if heads is not None and not any(
            item.name == "num_heads" for item in fields(family)
        ):
            raise ValueError(f"token_mixer_num_heads is unused by {family.__name__}.")
        if family is MixerAttentionConfig and set(values) <= {"attention_option"}:
            return default

        memory = default.source_memory_config
        if (
            isinstance(memory, DynamicMemoryConfig)
            and family is not MixerAttentionConfig
        ):
            raise ValueError("Per-token source memory requires MixerAttentionConfig.")
        # Each projected role rebinds the existing token stack to its feature
        # widths. The original positional mixer keeps the token-axis width.
        projected = SelfAttentionConfig(
            batch_size=batch_size,
            num_heads=1 if heads is None else heads,
            embedding_dim=default.embedding_dim,
            query_key_projection_dim=default.embedding_dim,
            value_projection_dim=default.embedding_dim,
            target_sequence_length=default.sequence_length,
            source_sequence_length=default.sequence_length,
            target_dtype=torch.float32,
            dropout_probability=0.0,
            zero_attention_flag=False,
            causal_attention_mask_flag=False,
            add_key_value_bias_flag=False,
            source_memory_flag=memory is not None,
            source_memory_config=cast(AttentionSourceMemoryConfig | None, memory),
            average_attention_weights_flag=False,
            return_attention_weights_flag=False,
            batch_first_flag=True,
            projection_model_config=default.mixing_model_config,
            projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
        )
        return select_attention(projected, replace(options, attention_option=family))
