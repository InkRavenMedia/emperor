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
class EvolvingGraphLayerState(LayerState):
    """Optional graph inputs and final diagnostics, always in batch-first order."""

    key_padding_mask: Tensor | None = None
    attention_mask: Tensor | None = None
    initial_addresses: Tensor | None = None
    initial_edge_features: Tensor | None = None
    allowed_destinations: Tensor | None = None
    addresses: Tensor | None = field(default=None, repr=False)
    edge_features: Tensor | None = field(default=None, repr=False)

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, EvolvingGraphLayerState):
            self.addresses = context.addresses
            self.edge_features = context.edge_features


@dataclass(frozen=True, kw_only=True)
class EvolvingGraphState(StandardRecurrentState):
    addresses: Tensor
    edge_features: Tensor
    allowed: Tensor
    active: Tensor

    def detach(self) -> Self:
        return replace(
            super().detach(),
            addresses=self.addresses.detach(),
            edge_features=self.edge_features.detach(),
        )


@dataclass(kw_only=True)
class EvolvingGraphOutput(LayerState):
    """A complete transition can feed either branch of the shared depth handoff."""

    addresses: Tensor
    edge_features: Tensor
    context: LayerState

    def detach_recurrent_context(self) -> Self:
        return replace(
            self,
            addresses=self.addresses.detach(),
            edge_features=self.edge_features.detach(),
            context=self.context.detach_recurrent_context(),
        )
