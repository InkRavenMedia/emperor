from __future__ import annotations

from torch import Tensor

from emperor.layers._state import (
    LayerState,
    accumulate_auxiliary_loss,
    reduce_auxiliary_loss,
)
from emperor.nn import Module


class LayerModuleBase(Module):
    def forward_hidden(self, hidden: Tensor) -> Tensor:
        """Run with fresh execution state and return only the hidden tensor."""
        input_state = LayerState(hidden=hidden)
        output_state = self(input_state)
        return output_state.hidden

    def forward_sequence(self, hidden: Tensor) -> LayerState:
        """Transform sequence rows with fresh execution state and return hidden/loss."""
        from emperor.layers._layer import Layer

        return Layer.run_model_on_sequence_rows(self, hidden)

    def _reduce_auxiliary_loss(self, loss: Tensor) -> Tensor:
        return reduce_auxiliary_loss(loss)

    def _accumulate_auxiliary_loss(
        self,
        loss: Tensor | None,
        auxiliary_loss: Tensor,
    ) -> Tensor:
        return accumulate_auxiliary_loss(loss, auxiliary_loss)
