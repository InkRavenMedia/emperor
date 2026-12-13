from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from emperor.layers import LayerState, RecurrentIterationSchedule
from emperor.neuron._config import NucleusConfig
from emperor.neuron._nucleus.validation import NucleusValidator
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.transformer import (
        TransformerDecoderLayerState,
        TransformerEncoderLayerState,
    )


class Nucleus(Module):
    VALIDATOR = NucleusValidator

    def __init__(
        self,
        cfg: NucleusConfig,
        overrides: NucleusConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_config_types(cfg, overrides, NucleusConfig)
        self.cfg = self._override_config(cfg, overrides)
        self.model_config = self.cfg.model_config
        self.VALIDATOR.validate(self)
        assert self.model_config is not None
        self.model = self.model_config.build()

    @property
    def processing_iteration_schedule(self) -> RecurrentIterationSchedule | None:
        """Return the configured processor's own recurrent depth schedule."""
        schedule = getattr(self.model, "recurrent_iteration_schedule", None)
        if isinstance(schedule, RecurrentIterationSchedule):
            return schedule
        return None

    def forward(
        self,
        input: Tensor | TransformerEncoderLayerState | TransformerDecoderLayerState,
    ) -> Tensor | TransformerEncoderLayerState | TransformerDecoderLayerState:
        if not isinstance(input, Tensor):
            self.VALIDATOR.validate_sequence_state("Nucleus input", input)
            self.VALIDATOR.validate_sequence_input(input.hidden)
            return self.model(input)

        self.VALIDATOR.validate_forward_input(input)
        record_loss = LayerState.loss_recorder(self)
        if record_loss is None:
            return self.model(input)
        state = self.__process_with_loss(input)
        record_loss(state.loss)
        return state.hidden

    def __process_with_loss(self, input: Tensor) -> LayerState:
        run_with_state = getattr(self.model, "forward_state", None)
        if not callable(run_with_state):
            return LayerState.run_tensor_module(self.model, input)
        state = run_with_state(input)
        if not isinstance(state, LayerState):
            raise TypeError("The nucleus model's forward_state must return LayerState")
        return state
