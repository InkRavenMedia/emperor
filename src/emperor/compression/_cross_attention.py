"""Batch-first attention shared by latent reads and original-position writes."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import RecurrentSlotLayout
from emperor.compression._attention_validation import CrossAttentionDecoderValidator
from emperor.compression._methods import (
    CrossAttentionDecoderConfig,
    DecoderConfig,
    LatentResamplerConfig,
)
from emperor.compression._options import DecoderQueryOptions
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.attention import MultiHeadAttentionConfig
    from emperor.layers import LayerState


class CrossAttention(nn.Module):
    """Keep the internal batch layout local to each projected attention model."""

    def __init__(
        self,
        config: LatentResamplerConfig | CrossAttentionDecoderConfig,
        input_dim: int,
        max_slots: int,
    ) -> None:
        super().__init__()
        self.model: nn.Module
        if config.attention_config is None:
            self.model = nn.MultiheadAttention(
                input_dim, config.num_heads or 1, batch_first=True
            )
        else:
            template = self.bind_template(config, input_dim, max_slots)
            self.batch_first = template.batch_first_flag is not False
            self.model = template.build()

    @staticmethod
    def bind_template(
        config: LatentResamplerConfig | CrossAttentionDecoderConfig,
        input_dim: int,
        max_slots: int,
    ) -> MultiHeadAttentionConfig:
        template = config.attention_config
        assert template is not None
        read = isinstance(config, LatentResamplerConfig)
        target = template.target_sequence_length
        source = template.source_sequence_length
        return replace(
            template,
            embedding_dim=input_dim,
            num_heads=config.num_heads or template.num_heads or 1,
            target_sequence_length=max_slots if read and target is None else target,
            source_sequence_length=max_slots if not read and source is None else source,
        )

    def forward(self, query: Tensor, source: Tensor) -> tuple[Tensor, Tensor | None]:
        if isinstance(self.model, nn.MultiheadAttention):
            output, _ = self.model(query, source, source, need_weights=False)
            return output, None

        # A supplied attention can own a different target dtype. Follow the actual
        # weights after a later model.to(...) conversion too.
        dtype = next(self.model.parameters(), source).dtype
        query = query.to(dtype=dtype)
        source = source.to(dtype=dtype)
        length = query.size(1)
        if not self.batch_first:
            query, source = query.transpose(0, 1), source.transpose(0, 1)
        with RecurrentSlotLayout.bind(length, batch_first=self.batch_first):
            output, _, loss = self.model(query, source, source)
        if not self.batch_first:
            output = output.transpose(0, 1)
        return output, loss


class CrossAttentionDecoder(Module):
    VALIDATOR = CrossAttentionDecoderValidator

    def __init__(
        self,
        config: CrossAttentionDecoderConfig,
        overrides: DecoderConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_overrides(overrides)
        self.cfg = self._override_config(config, overrides)
        self.VALIDATOR.validate(self.cfg)
        width = cast(int, self.cfg.input_dim)
        self.attention = CrossAttention(self.cfg, width, cast(int, self.cfg.max_slots))
        self.query_option = self.cfg.query_option or DecoderQueryOptions.INPUT
        self.query_embeddings = (
            nn.Embedding(cast(int, self.cfg.max_positions), width)
            if self.query_option is DecoderQueryOptions.LEARNED
            else None
        )

    def forward(
        self,
        original: Tensor,
        processed: Tensor,
        positions: Tensor | None,
        state_type: type[LayerState],
    ) -> tuple[Tensor, Tensor | None]:
        self.VALIDATOR.validate_inputs(self.cfg, original, processed, positions)
        queries = self.__queries(original, positions)
        output, loss = self.attention(queries.to(dtype=processed.dtype), processed)
        return output.to(dtype=original.dtype), loss

    def __queries(self, original: Tensor, positions: Tensor | None) -> Tensor:
        if self.query_option is DecoderQueryOptions.INPUT:
            return original
        if positions is None:
            positions = torch.arange(original.size(1), device=original.device)[None, :]
        if self.query_embeddings is not None:
            return self.query_embeddings(positions).expand_as(original)
        width = original.size(-1)
        dtype = torch.float64 if original.dtype == torch.float64 else torch.float32
        pairs = torch.arange(0, width, 2, dtype=dtype, device=original.device)
        angles = positions[..., None] * torch.exp(pairs * (-math.log(10000) / width))
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        return encoding[..., :width].expand_as(original)
