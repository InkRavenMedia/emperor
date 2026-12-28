from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Self

from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(kw_only=True)
class LatentTreeLayerState(LayerState):
    """Expose the final root Q vector alongside the generic hidden readout."""

    key_padding_mask: Tensor | None = None
    action_values: Tensor | None = field(default=None, repr=False)

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, LatentTreeLayerState):
            self.action_values = context.action_values

    def detach_recurrent_context(self) -> Self:
        return replace(
            self,
            action_values=None
            if self.action_values is None
            else self.action_values.detach(),
        )
