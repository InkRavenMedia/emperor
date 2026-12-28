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
class AppendOnlyThoughtLayerState(LayerState):
    """Optional raw thought diagnostics [batch, original position, thought, width]."""

    key_padding_mask: Tensor | None = None
    thoughts: Tensor | None = field(default=None, repr=False)

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, AppendOnlyThoughtLayerState):
            self.thoughts = context.thoughts


@dataclass(frozen=True, kw_only=True)
class AppendOnlyThoughtState(StandardRecurrentState):
    """Private inserted embeddings are encoded once and shared by later passes."""

    padding: Tensor
    positions: Tensor
    begin: Tensor
    embeddings: tuple[Tensor, ...] = ()
    thoughts: tuple[Tensor, ...] = ()

    def detach(self) -> Self:
        return replace(
            super().detach(),
            embeddings=tuple(value.detach() for value in self.embeddings),
            thoughts=tuple(value.detach() for value in self.thoughts),
        )
