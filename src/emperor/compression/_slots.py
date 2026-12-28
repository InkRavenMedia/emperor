from __future__ import annotations

import math
from abc import abstractmethod
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.compression._base import Compression
from emperor.compression._options import CompressionAxisOptions

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class SlotCompression(Compression):
    """Run the same aggregation on valid token rows or independent feature vectors."""

    @staticmethod
    def _similarity_keys(features: Tensor, dtype: torch.dtype) -> Tensor:
        # Leave room for squared distances, dot products and sums. A narrow
        # similarity projection may already have overflowed before promotion.
        limit = math.sqrt(
            torch.finfo(dtype).max / (4 * features.size(-1) * features.size(1))
        )
        limit = min(limit, torch.finfo(features.dtype).max)
        return features.to(dtype).clamp(-limit, limit)

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        if self.axis is CompressionAxisOptions.FEATURE:
            # Shape-only checkpoint readers must distinguish a compressed inner
            # width from the external one, even for methods without parameters.
            self.register_buffer(
                "feature_dimensions", torch.tensor([self.input_dim, self.max_slots])
            )

    def _compress(
        self, hidden: Tensor, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None, object]:
        by_feature = self.axis is CompressionAxisOptions.FEATURE
        prefix = self.cfg.prefix_tokens
        if by_feature:
            tokens = hidden.reshape(-1, self.input_dim, 1)
        else:
            tokens = hidden[:, prefix:]
        slots, loss, context = self._pool(tokens, state_type, hidden.size(0))
        if by_feature:
            slots = slots.reshape(*hidden.shape[:-1], self.max_slots)
        elif prefix:
            slots = torch.cat((hidden[:, :prefix], slots), dim=1)
        return slots, loss, context if self.use_native_decoder else None

    def _decompress(
        self, hidden: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None]:
        by_feature = self.axis is CompressionAxisOptions.FEATURE
        prefix = self.cfg.prefix_tokens
        slots = (
            hidden.reshape(-1, self.max_slots, 1) if by_feature else hidden[:, prefix:]
        )
        tokens, loss = self._expand(slots, context, state_type, hidden.size(0))
        if by_feature:
            tokens = tokens.reshape(*hidden.shape[:-1], self.input_dim)
        elif prefix:
            tokens = torch.cat((hidden[:, :prefix], tokens), dim=1)
        return tokens, loss

    @abstractmethod
    def _pool(
        self, tokens: Tensor, state_type: type[LayerState], batch_size: int
    ) -> tuple[Tensor, Tensor | None, object]:
        pass

    @abstractmethod
    def _expand(
        self,
        slots: Tensor,
        context: object,
        state_type: type[LayerState],
        batch_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        pass
