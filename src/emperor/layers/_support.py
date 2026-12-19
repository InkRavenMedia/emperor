from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.compression import Compression, CompressionAxisOptions, CompressionConfig
from emperor.layers._state import LayerState
from emperor.nn import Module

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    class _RoutedState(Protocol):
        skip_mask: Tensor | None


class LayerModuleBase(Module):
    # Keep the batch and sequence axes distinct when forward_sequence is used.
    # FEATURE projections count images for schedules even though they map rows.
    requires_sequence_input = False

    def _build_compressor(
        self, config: CompressionConfig | None, width: int
    ) -> Compression | None:
        if config is None:
            return None
        compressor = config.build(CompressionConfig(input_dim=width))
        self.requires_sequence_input = True
        return compressor

    def _run_compressed_block(
        self,
        compressor: Compression,
        block: Callable[[LayerState], LayerState],
        state: LayerState,
    ) -> LayerState:
        if compressor.axis is CompressionAxisOptions.SEQUENCE and state.hidden.ndim < 3:
            raise ValueError(
                "Layer sequence compression requires separate batch and token axes."
            )
        restored = compressor(block, state)
        # Preserve state identity across layers and the stack's scoped residual history.
        state.hidden, state.loss = restored.hidden, restored.loss
        if hasattr(restored, "skip_mask"):
            cast("_RoutedState", state).skip_mask = restored.skip_mask
        return state

    def forward_hidden(self, hidden: Tensor) -> Tensor:
        """Run with fresh execution state and return only the hidden tensor."""
        input_state = LayerState(hidden=hidden)
        output_state = self(input_state)
        return output_state.hidden

    def forward_sequence(self, hidden: Tensor) -> LayerState:
        """Transform sequence rows with fresh execution state and return hidden/loss."""
        from emperor.layers._layer import Layer

        if self.requires_sequence_input:
            Layer.VALIDATOR.validate_sequence_input(hidden)
            return self(LayerState(hidden))
        return Layer.run_model_on_sequence_rows(self, hidden)

    def _reduce_auxiliary_loss(self, loss: Tensor) -> Tensor:
        """Allow layer variants to override the default per-module reduction."""
        return LayerState.reduce_auxiliary_loss(loss)

    def _accumulate_auxiliary_loss(
        self,
        loss: Tensor | None,
        auxiliary_loss: Tensor,
    ) -> Tensor:
        if loss is None:
            return auxiliary_loss
        return loss + auxiliary_loss
