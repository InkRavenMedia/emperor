import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from emperor.attention._config import AttentionNormalizerOptions, AttentionScoreOptions
from emperor.attention._ops.normalization import Entmax
from emperor.attention._ops.processing import MaskedAttentionProcessor

if TYPE_CHECKING:
    from emperor.attention._config import SelfAttentionConfig
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import (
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
        self.logit_scale: torch.nn.Parameter | None = None
        if cfg.score_mode is AttentionScoreOptions.COSINE:
            self.logit_scale = torch.nn.Parameter(
                torch.full(
                    (self.num_heads, 1, 1),
                    math.log(cfg.cosine_scale or 10.0),
                    dtype=cfg.target_dtype,
                )
            )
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

    def _compute_raw_masked_attention_logits(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> Tensor:
        query, key = attention_inputs.query, attention_inputs.key
        if query.dtype in (torch.float16, torch.bfloat16):
            with self._accumulation_context(query):
                return self.__scores(query.float(), key.float(), attention_inputs)
        return self.__scores(query, key, attention_inputs)

    def __scores(
        self, query: Tensor, key: Tensor, attention_inputs: "MultiHeadAttentionInputs"
    ) -> Tensor:
        layout = attention_inputs.runtime_layout
        if self.rotary_base is not None:
            token_length = (
                layout.real_source_sequence_length
                if self.source_memory_flag and layout is not None
                else None
            )
            query = self.__rotate_positions(query, self.rotary_base)
            key = self.__rotate_positions(key, self.rotary_base, token_length)
        if self.logit_scale is None:
            scaled_query = self._scale_query(query)
        else:
            scale = self.logit_scale.to(query.dtype).clamp(max=math.log(100.0)).exp()
            # Limit zero-vector gradients before returning them to half precision.
            floor = (
                math.sqrt(torch.finfo(torch.float16).eps)
                if attention_inputs.query.dtype == torch.float16
                else 1e-6
            )
            normalized = self.__unit_vectors(query, floor)
            scaled_query = (
                normalized.reshape(-1, self.num_heads, query.size(1), query.size(2))
                * scale
            ).flatten(0, 1)
            key = self.__unit_vectors(key, floor)
        logits = self._apply_per_source_head(scaled_query, key.transpose(-2, -1))
        relative_logits = self._compute_relative_position_logits(
            scaled_query, key.size(-2), layout, query_is_scaled=True
        )
        if relative_logits is not None:
            logits = relative_logits + logits
        return self._add_attention_mask(logits, attention_inputs.merged_attention_mask)

    @staticmethod
    def __unit_vectors(tensor: Tensor, floor: float) -> Tensor:
        # Rescale before taking the norm so finite large components cannot overflow it.
        magnitude = tensor.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        reduced = tensor / magnitude
        return F.normalize(reduced, dim=-1, eps=floor)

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
