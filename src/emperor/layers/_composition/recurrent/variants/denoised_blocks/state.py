from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Self

from emperor.layers._composition.recurrent.variants.standard import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(kw_only=True)
class DenoisedBlocksLayerState(LayerState):
    """Optional controlled Gaussian inputs and generated codes [batch, block, slot, channel]."""

    key_padding_mask: Tensor | None = None
    initial_noise: Tensor | None = None
    committed_blocks: Tensor | None = field(default=None, repr=False)

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, DenoisedBlocksLayerState):
            self.committed_blocks = context.committed_blocks


@dataclass(frozen=True, kw_only=True)
class DenoisedBlocksState(StandardRecurrentState):
    """Fixed conditioning and an append-only sequence of differentiable commitments."""

    prompt: Tensor
    padding: Tensor
    noise: Tensor | None
    committed: tuple[Tensor, ...] = ()

    def detach(self) -> Self:
        return replace(
            super().detach(),
            committed=tuple(item.detach() for item in self.committed),
        )
