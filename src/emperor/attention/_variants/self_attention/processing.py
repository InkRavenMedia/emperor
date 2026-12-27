from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.attention._config import AttentionNormalizerOptions
from emperor.attention._ops.normalization import Entmax
from emperor.attention._ops.processing import MaskedAttentionProcessor

if TYPE_CHECKING:
    from emperor.attention._config import SelfAttentionConfig
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )


class SelfAttentionProcessor(MaskedAttentionProcessor):
    def __init__(
        self,
        cfg: "SelfAttentionConfig",
        projector: "ProjectorBase",
        reshaper: "ReshaperBase",
    ) -> None:
        super().__init__(cfg, projector, reshaper)
        self.average_attention_weights_flag = bool(cfg.average_attention_weights_flag)
        self.return_attention_weights_flag = bool(cfg.return_attention_weights_flag)
        self.source_memory_flag = bool(cfg.source_memory_flag)
        self.rotary_base = cfg.rotary_base
        self.alpha = 1.0
        if cfg.normalizer is AttentionNormalizerOptions.SPARSEMAX:
            self.alpha = 2.0
        elif cfg.normalizer is AttentionNormalizerOptions.ENTMAX:
            self.alpha = 1.5 if cfg.entmax_alpha is None else cfg.entmax_alpha

    def _compute_normalized_attention_weights(
        self, raw_attention_logits: Tensor
    ) -> Tensor:
        if self.alpha == 1.0:
            return super()._compute_normalized_attention_weights(raw_attention_logits)
        return Entmax.apply(raw_attention_logits, self.alpha)

    def compute_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> tuple[Tensor, Tensor | None]:
        runtime_layout = attention_inputs.runtime_layout
        attention_weights = self._compute_masked_attention_weights(attention_inputs)
        weighted_values = self.__compute_weighted_values(
            attention_inputs,
            attention_weights,
        )
        attention_output = self._compute_attention_output(
            weighted_values, attention_inputs.projection_state, runtime_layout
        )
        attention_weights = self.__format_attention_weights(
            attention_weights, runtime_layout
        )

        return attention_output, attention_weights

    def _compute_raw_masked_attention_logits(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> Tensor:
        query, key = attention_inputs.query, attention_inputs.key
        layout = attention_inputs.runtime_layout
        if self.rotary_base is not None:
            token_length = (
                layout.real_source_sequence_length
                if self.source_memory_flag and layout is not None
                else None
            )
            query = self.__rotate_positions(query, self.rotary_base)
            key = self.__rotate_positions(key, self.rotary_base, token_length)
        scaled_query = self._scale_query(query)
        logits = torch.bmm(scaled_query, key.transpose(-2, -1))
        relative_logits = self._compute_relative_position_logits(
            scaled_query, key.size(-2), layout, query_is_scaled=True
        )
        if relative_logits is not None:
            logits = relative_logits + logits
        return self._add_attention_mask(logits, attention_inputs.merged_attention_mask)

    @staticmethod
    def __rotate_positions(
        features: Tensor, rotary_base: float, token_length: int | None = None
    ) -> Tensor:
        if token_length is None:
            token_length = features.size(-2)
        token_features = features[..., :token_length, :]
        head_dim = features.shape[-1]
        frequency_dtype = (
            torch.float64 if features.dtype == torch.float64 else torch.float32
        )
        pair_indices = torch.arange(
            0, head_dim, 2, device=features.device, dtype=frequency_dtype
        )
        inverse_frequencies = rotary_base ** (-pair_indices / head_dim)
        positions = torch.arange(
            token_length,
            device=features.device,
            dtype=frequency_dtype,
        )
        angles = positions[:, None] * inverse_frequencies
        cosine, sine = angles.cos().to(features.dtype), angles.sin().to(features.dtype)
        even, odd = token_features[..., 0::2], token_features[..., 1::2]
        rotated_tokens = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        ).flatten(-2)
        return torch.cat((rotated_tokens, features[..., token_length:, :]), dim=-2)

    def __compute_weighted_values(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
        attention_weights: Tensor,
    ) -> Tensor:
        weighted_values = torch.bmm(attention_weights, attention_inputs.value)
        weighted_values = weighted_values.transpose(0, 1)
        weighted_values = weighted_values.contiguous()
        target_sequence_length = weighted_values.size(0)
        batch_size = self._resolve_batch_size(attention_inputs.runtime_layout)
        return weighted_values.view(
            target_sequence_length * batch_size,
            self.value_projection_dim,
        )

    def __format_attention_weights(
        self,
        attention_weights: Tensor,
        runtime_layout: "AttentionRuntimeLayout | None",
    ) -> Tensor | None:
        if not self.return_attention_weights_flag:
            return None

        batch_size = self._resolve_batch_size(runtime_layout)
        target_sequence_length = self._resolve_target_sequence_length(runtime_layout)
        source_sequence_length = attention_weights.size(-1)
        attention_weights_shape = (
            batch_size,
            self.num_heads,
            target_sequence_length,
            source_sequence_length,
        )
        attention_weights = attention_weights.view(attention_weights_shape)
        attention_weights = self.__maybe_average_attention_weights(attention_weights)

        if runtime_layout is not None and not runtime_layout.input_was_batched:
            return attention_weights.squeeze(0)
        return attention_weights

    def __maybe_average_attention_weights(self, attention_weights: Tensor) -> Tensor:
        if self.average_attention_weights_flag:
            return attention_weights.mean(dim=1)
        return attention_weights
