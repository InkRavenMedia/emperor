from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from emperor.layers import Layer, LayerConfig, LayerStack, LayerState
from emperor.transformer.sequence_expansion._model import SequenceExpansion
from emperor.transformer.sequence_expansion._state import SequenceExpansionState
from emperor.transformer.sequence_expansion._validation import (
    TransformerExpansionBlockValidator,
)

if TYPE_CHECKING:
    from emperor.halting import HaltingInterface, HaltingStateBase
    from emperor.layers import GateConfig
    from emperor.memory import MemoryInterface
    from emperor.nn import Module
    from emperor.transformer.sequence_expansion._config import SequenceExpansionConfig


class SequenceExpansionBlockLayer(Layer):
    """Expand before residual capture, committing state only after the block succeeds."""

    VALIDATOR = TransformerExpansionBlockValidator

    def __init__(self, cfg: LayerConfig, overrides: LayerConfig | None = None) -> None:
        self.VALIDATOR.validate_config_family(cfg, overrides)
        super().__init__(cfg, overrides)
        self.sequence_expansion_config: SequenceExpansionConfig | None = getattr(
            self.cfg, "sequence_expansion_config", None
        )
        self.sequence_expansion = cast(
            SequenceExpansion | None,
            self._build_from_config(
                self.sequence_expansion_config, embedding_dim=self.input_dim
            ),
        )

    def forward(self, state: LayerState) -> LayerState:
        if self.sequence_expansion is None:
            return super().forward(state)

        self.VALIDATOR.validate_expansion_state(state)
        # Replacing fields keeps autograd links but protects the caller from a
        # downstream rejection, including limits that depend on predicted counts.
        expanded = super().forward(replace(state))
        state.commit_recurrent_context(expanded)
        state.hidden = expanded.hidden
        state.loss = expanded.loss
        return state

    def _handle_layer_input(self, state: LayerState) -> LayerState:
        if self.sequence_expansion is None:
            return state
        expanding = cast(SequenceExpansionState, state)
        result = self.sequence_expansion(
            expanding.hidden,
            expanding.expansion_padding_mask,
            position_offset=expanding.expansion_position_offset,
        )
        expanding.apply_expansion(result)
        if result.loss is not None:
            expanding.loss = self._accumulate_auxiliary_loss(
                expanding.loss, self._reduce_auxiliary_loss(result.loss)
            )
        return expanding

    def _bind_shared_gate(self, config: GateConfig, model: Module) -> None:
        if self.sequence_expansion is not None:
            raise ValueError("SequenceExpansion does not support shared gates.")
        super()._bind_shared_gate(
            config, LayerStack.VALIDATOR.validate_shared_gate_model(model)
        )

    def _bind_shared_halting(self, model: HaltingInterface[HaltingStateBase]) -> None:
        if self.sequence_expansion is not None:
            raise ValueError("SequenceExpansion does not support shared halting.")
        super()._bind_shared_halting(model)

    def _bind_shared_memory(self, model: MemoryInterface) -> None:
        if self.sequence_expansion is not None:
            raise ValueError("SequenceExpansion does not support shared layer memory.")
        super()._bind_shared_memory(model)
