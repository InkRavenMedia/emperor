"""Read a sequence into learned latent queries with shared refinement weights."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from emperor.compression._attention_validation import LatentResamplerValidator
from emperor.compression._base import Compression, OutputQueries
from emperor.compression._cross_attention import CrossAttention
from emperor.compression._methods import LatentResamplerConfig

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class LatentResamplerCompression(Compression):
    METHOD_CONFIG = LatentResamplerConfig
    VALIDATOR = LatentResamplerValidator

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        method = self.cfg.method_or_default(LatentResamplerConfig)
        self.read_iterations = method.read_iterations or 1
        self.reader = CrossAttention(method, self.input_dim, self.max_slots)
        self.latents = nn.Parameter(torch.empty(self.max_slots, self.input_dim))
        self._initialize_parameters(self.latents)

    def _compress(
        self, hidden: Tensor, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None, OutputQueries | None]:
        count = min(self.max_slots, hidden.size(1))
        queries = self.latents[:count].to(dtype=hidden.dtype)
        slots = queries.expand(hidden.size(0), -1, -1)
        loss = None
        for _ in range(self.read_iterations):
            update, read_loss = self.reader(slots, hidden)
            slots = slots + update.to(dtype=hidden.dtype)
            loss = state_type.sum_losses(loss, read_loss)
        return slots, loss, OutputQueries(hidden) if self.use_native_decoder else None

    def _decompress(
        self, hidden: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None]:
        assert self.decoder is not None and isinstance(context, OutputQueries)
        return self.decoder(context.original, hidden, context.positions, state_type)
