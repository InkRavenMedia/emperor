from dataclasses import dataclass, replace
from typing import Self

from torch import Tensor

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState


@dataclass(frozen=True, kw_only=True)
class GlobalWorkspaceState(StandardRecurrentState):
    """Slots and batch-first padding belong to one branch of one forward."""

    slots: Tensor
    padding: Tensor | None

    def detach(self) -> Self:
        return replace(super().detach(), slots=self.slots.detach())


@dataclass(kw_only=True)
class GlobalWorkspaceOutput(LayerState):
    """Carry the shared boundary's slot update to both handoff branches."""

    slots: Tensor

    def detach_recurrent_context(self) -> Self:
        return replace(self, slots=self.slots.detach())
