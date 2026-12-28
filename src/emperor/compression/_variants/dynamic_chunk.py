from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.compression._base import Compression
from emperor.compression._methods import DynamicChunkConfig
from emperor.compression._projection import RowProjection
from emperor.compression._variants.dynamic_validation import DynamicChunkValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


@dataclass(frozen=True)
class ChunkLayout:
    membership: Tensor
    lengths: Tensor

    @property
    def offsets(self) -> Tensor:
        return self.lengths.cumsum(dim=1) - self.lengths

    @property
    def counts(self) -> Tensor:
        return self.membership[:, -1] + 1

    def select(self, rows: Tensor, size: int) -> ChunkLayout:
        return ChunkLayout(self.membership[rows], self.lengths[rows, :size])


class DynamicChunkCompression(Compression):
    """Route hard contiguous chunks and learn boundary confidence through pooling."""

    METHOD_CONFIG = DynamicChunkConfig
    VALIDATOR = DynamicChunkValidator

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        settings = self.cfg.method_or_default(DynamicChunkConfig)
        self.threshold = 0.5 if settings.threshold is None else settings.threshold
        self.temperature = settings.temperature or 1.0
        self.boundary = RowProjection(settings.boundary_model_config, self.input_dim, 1)

    def __layout(
        self, logits: Tensor, probabilities: Tensor, capacity: int
    ) -> ChunkLayout:
        # Rank before sigmoid saturation can tie distinct scores. The first
        # position starts a chunk, and equal logits favor earlier boundaries.
        order = logits[:, 1:].argsort(dim=1, descending=True, stable=True)[
            :, : capacity - 1
        ]
        selected = probabilities[:, 1:].gather(1, order) >= self.threshold
        starts = torch.zeros_like(probabilities, dtype=torch.long)
        starts.scatter_(1, order + 1, selected.long())
        membership = starts.cumsum(dim=1)
        lengths = starts.new_zeros((starts.size(0), capacity))
        lengths.scatter_add_(1, membership, torch.ones_like(starts))
        return ChunkLayout(membership, lengths)

    def _compress(
        self, hidden: Tensor, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None, ChunkLayout]:
        logits, loss = self.boundary(hidden, state_type)
        capacity = min(self.max_slots, hidden.size(1))
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        scale = self._temperature(self.temperature, logits)
        scores = logits.squeeze(-1).to(dtype)
        probabilities = (scores / scale).sigmoid()
        layout = self.__layout(scores, probabilities, capacity)
        # Hard decisions have no derivative. The same scores weight values within
        # each chunk, providing a differentiable path to the boundary model.
        weights = 1 + probabilities
        masses = weights.new_zeros(layout.lengths.shape)
        masses.scatter_add_(1, layout.membership, weights)
        sums = weights.new_zeros((*layout.lengths.shape, self.input_dim))
        indices = layout.membership.unsqueeze(-1).expand_as(hidden)
        sums.scatter_add_(1, indices, hidden.to(dtype) * weights.unsqueeze(-1))
        pooled = sums / masses.clamp_min(1).unsqueeze(-1)
        return pooled.to(hidden.dtype), loss, layout

    def _decompress(
        self, hidden: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, None]:
        membership = cast(ChunkLayout, context).membership
        indices = membership.unsqueeze(-1).expand(-1, -1, self.input_dim)
        return hidden.gather(1, indices), None

    def _run_bucket(
        self,
        block: Callable[[LayerState], LayerState],
        state: LayerState,
        features: Tensor,
        batch: Tensor,
        sequence_first: bool,
        positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        slots, loss, layout = self._compress(features, type(state))
        counts = self._count_values(layout.counts)
        if len(set(counts)) == 1:
            return self._run_slots(
                block,
                state,
                features,
                batch,
                sequence_first,
                slots[:, : counts[0]],
                layout if self.use_native_decoder else None,
                positions,
                loss,
            )

        output = torch.empty_like(features)
        with self._count_groups(block, counts, features.device) as (batches, group):
            for size, rows in batches:
                with group():
                    # Native restoration only needs membership. Avoid materializing
                    # a second full-resolution input for each subset.
                    restored, group_loss = self._run_slots(
                        block,
                        state,
                        features if self.use_native_decoder else features[rows],
                        batch[rows],
                        sequence_first,
                        slots[rows, :size],
                        layout.select(rows, size) if self.use_native_decoder else None,
                        positions[rows]
                        if positions is not None and not self.use_native_decoder
                        else None,
                    )
                output.index_copy_(0, rows, restored)
                loss = state.sum_losses(loss, group_loss)
        return output, loss
