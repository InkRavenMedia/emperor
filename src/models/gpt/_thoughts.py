from dataclasses import dataclass, replace
from typing import cast

from torch import Tensor, nn

from emperor.config import ModelConfig
from emperor.layers import (
    AppendOnlyThoughtRecurrentConfig,
    LayerNormalizationDelegate,
    LayerState,
)
from models._sequence_expansion import with_expansion_attention_capacity


def prepare_thought_decoder(config: ModelConfig) -> ModelConfig:
    stages = config.experiment_config
    decoder = getattr(stages, "decoder_config", None)
    if not isinstance(decoder, AppendOnlyThoughtRecurrentConfig):
        return config
    decoder = decoder.with_defaults()
    if stages is None or any(
        getattr(stages, field, None) is not None
        for field in (
            "contextual_embedding_config",
            "hierarchical_embedding_config",
            "hierarchical_language_model_config",
        )
    ):
        raise ValueError(
            "Append-only thoughts require the standard GPT token embedding."
        )
    position = getattr(stages, "positional_embedding_config", None)
    if position is None or config.sequence_length is None or decoder.max_steps is None:
        raise ValueError(
            "Private thoughts require positional capacity and a depth limit."
        )
    if decoder.use_package_embedding_flag is False:
        raise ValueError(
            "GPT requires use_package_embedding_flag=True for private positions."
        )
    extra = decoder.max_steps + 2
    capacity = config.sequence_length + extra
    if capacity > cast(int, decoder.max_prefix_tokens):
        raise ValueError(
            "The configured GPT context and thoughts exceed max_prefix_tokens."
        )
    if config.sequence_length * (decoder.max_steps + 1) > cast(
        int, decoder.max_prefix_calls
    ):
        raise ValueError(
            "The GPT context and all end-marker passes exceed max_prefix_calls."
        )
    if (config.batch_size or 1) * config.sequence_length * decoder.max_steps * (
        config.hidden_dim or 1
    ) > cast(int, decoder.max_thought_elements):
        raise ValueError("The configured GPT batch exceeds max_thought_elements.")
    augmented = with_expansion_attention_capacity(
        replace(decoder, use_package_embedding_flag=True),
        config.sequence_length,
        private_positions=extra,
    )
    return replace(
        config,
        experiment_config=replace(
            stages,
            positional_embedding_config=replace(position, num_embeddings=capacity),
            decoder_config=augmented,
        ),
    )


@dataclass(frozen=True)
class ThoughtEmbedding:
    table: Tensor
    input_norm: LayerNormalizationDelegate
    dropout: nn.Dropout
    output_norm: LayerNormalizationDelegate

    def __call__(self, values: Tensor, positions: Tensor) -> Tensor:
        hidden = values + self.table[positions]
        normalized = self.input_norm.before_model(LayerState(hidden=hidden))
        return self.dropout(normalized.hidden)

    def normalize_feedback(self, hidden: Tensor) -> Tensor:
        return self.output_norm.before_model(LayerState(hidden=hidden)).hidden
