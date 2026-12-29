from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from emperor.compression import Compression
from emperor.layers import Layer, LayerConfig, LayerState
from emperor.transformer.sequence_expansion._model import SequenceExpansion
from emperor.transformer.sequence_expansion._state import SequenceExpansionState
from emperor.transformer.sequence_expansion._validation import (
    TransformerExpansionBlockValidator,
)

if TYPE_CHECKING:
    from emperor.halting import HaltingInterface, HaltingStateBase
    from emperor.layers import GateCompositionConfig
    from emperor.memory import MemoryInterface
    from emperor.nn import Module
    from emperor.transformer.sequence_expansion._config import SequenceExpansionConfig


class SequenceExpansionBlockLayer(Layer):
    VALIDATOR = TransformerExpansionBlockValidator

    def __init__(self, cfg: LayerConfig, overrides: LayerConfig | None = None) -> None:
        self.VALIDATOR.validate_config_family(cfg, overrides)
        super().__init__(cfg, overrides)
        self.sequence_expansion_config: SequenceExpansionConfig | None = getattr(
            self.cfg, "sequence_expansion_config", None
        )
        if (
            self.sequence_expansion_config is not None
            and self.sequence_expansion_config.policy is not None
            and not self.sequence_expansion_config.policy.enabled
        ):
            self.sequence_expansion_config = None
        self.sequence_expansion = cast(
            SequenceExpansion | None,
            self._build_from_config(
                self.sequence_expansion_config, embedding_dim=self.input_dim
            ),
        )

    def forward(
        self, state: LayerState, *, compressors: tuple[Compression, ...] = ()
    ) -> LayerState:
        if self.sequence_expansion is None:
            return super().forward(state, compressors=compressors)

        if self.sequence_expansion.policy is not None:
            self.sequence_expansion.grow(state, 1)
            return super().forward(state, compressors=compressors)
        self.VALIDATOR.validate_expansion_state(state)
        expanded = super().forward(replace(state))
        state.commit_recurrent_context(expanded)
        state.hidden = expanded.hidden
        state.loss = expanded.loss
        return state

    def _handle_layer_input(self, state: LayerState) -> LayerState:
        if (
            self.sequence_expansion is None
            or self.sequence_expansion.policy is not None
        ):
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

    def _bind_shared_gate(self, config: GateCompositionConfig, model: Module) -> None:
        self.VALIDATOR.validate_shared_gate(self.sequence_expansion, model)
        super()._bind_shared_gate(config, model)

    def _bind_shared_halting(self, model: HaltingInterface[HaltingStateBase]) -> None:
        self.VALIDATOR.validate_shared_controller(self.sequence_expansion, "halting")
        super()._bind_shared_halting(model)

    def _bind_shared_memory(self, model: MemoryInterface) -> None:
        self.VALIDATOR.validate_shared_controller(
            self.sequence_expansion, "layer memory"
        )
        super()._bind_shared_memory(model)
