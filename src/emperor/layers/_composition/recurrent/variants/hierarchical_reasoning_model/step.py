from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast

from emperor.layers._composition.recurrent.runtime.step import RecurrentStep
from emperor.layers._composition.recurrent.state import RecurrentState
from emperor.layers._composition.recurrent.validation import (
    HierarchicalReasoningModelRecurrentValidator,
)
from emperor.layers._composition.recurrent.variants.hierarchical_reasoning_model.state import (
    HierarchicalReasoningModelState,
)

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.config import (
        HierarchicalReasoningModelRecurrentConfig,
    )
    from emperor.layers._state import LayerState
    from emperor.nn import Module


class HierarchicalReasoningModelStep(RecurrentStep[HierarchicalReasoningModelState]):
    supervision_state_fields = ("high", "low", "fixed_input")
    VALIDATOR = HierarchicalReasoningModelRecurrentValidator

    if TYPE_CHECKING:
        high_initial: Tensor
        low_initial: Tensor

    def __init__(self, cfg: HierarchicalReasoningModelRecurrentConfig) -> None:
        super().__init__(cfg)
        assert cfg.low_cycles is not None
        assert cfg.initialization_standard_deviation is not None
        self.low_cycles: int = cfg.low_cycles
        self.initialization_standard_deviation: float = (
            cfg.initialization_standard_deviation
        )
        self.__register_initial_buffers()
        self.high_model = self._build_transition_model(
            cfg.high_block_config, role="high_block_config"
        )
        self.low_model = self._build_transition_model(
            cfg.low_block_config, role="low_block_config"
        )
        validator = cast(
            type[HierarchicalReasoningModelRecurrentValidator], self.VALIDATOR
        )
        validator.validate_role_ownership(self.high_model, self.low_model)

    def __register_initial_buffers(self) -> None:
        for buffer_name in ("high_initial", "low_initial"):
            initial_buffer = RecurrentState.new_initial_buffer(
                cast(int, self.cfg.output_dim), self.initialization_standard_deviation
            )
            self.register_buffer(buffer_name, initial_buffer, persistent=True)

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> HierarchicalReasoningModelState:
        validator = cast(
            type[HierarchicalReasoningModelRecurrentValidator], self.VALIDATOR
        )
        validator.validate_initial_buffers(
            state.hidden,
            high_initial=self.high_initial,
            low_initial=self.low_initial,
            expected_feature_dim=cast(int, self.cfg.output_dim),
        )
        initial_shape = (1,) * (state.hidden.ndim - 1) + (state.hidden.shape[-1],)
        high = self.high_initial.view(initial_shape).expand_as(state.hidden)
        low = self.low_initial.view(initial_shape).expand_as(state.hidden)
        return HierarchicalReasoningModelState(
            fixed_input=state.hidden,
            high=high,
            residual_state=self.pipeline.new_recurrent_residual_state(high),
            low=low,
            initial_loss=state.loss if include_caller_loss else None,
            auxiliary_losses=(),
            context_state=state,
            transition_index=0,
        )

    def forward(
        self,
        recurrent_state: HierarchicalReasoningModelState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> HierarchicalReasoningModelState:
        return super().forward(recurrent_state, tracks_gradients, observe_transition)

    def compute_output(
        self,
        recurrent_state: HierarchicalReasoningModelState,
        target_state: HierarchicalReasoningModelState | None = None,
    ) -> LayerState:
        if self.updates_answer(recurrent_state.transition_index):
            high_input = recurrent_state.high + recurrent_state.low
            high_index = recurrent_state.transition_index // (self.low_cycles + 1)
            return self.pipeline.process_recurrent_transition(
                recurrent_state.layer_state_for_transition(high_input),
                run_model=partial(self.__run_block, update_high=True),
                recurrent_state=recurrent_state,
                residual_step_index=high_index,
                target_state=target_state,
            )
        low_input = (
            recurrent_state.low + recurrent_state.high + recurrent_state.fixed_input
        )
        return self.__run_block(
            recurrent_state.layer_state_for_transition(low_input), update_high=False
        )

    @property
    def transitions_per_answer(self) -> int:
        return self.low_cycles + 1

    @property
    def answer_block(self) -> Module:
        return self.high_model

    def updates_answer(self, transition_index: int) -> bool:
        phase_index = transition_index % (self.low_cycles + 1)
        return phase_index >= self.low_cycles

    def __run_block(self, state: LayerState, *, update_high: bool) -> LayerState:
        block = self.high_model if update_high else self.low_model
        return self._call_transition_block(
            block,
            state,
            role="high_block_config" if update_high else "low_block_config",
        )

    def update_state(
        self,
        recurrent_state: HierarchicalReasoningModelState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> HierarchicalReasoningModelState:
        updates_high = self.updates_answer(recurrent_state.transition_index)
        previous_hidden = recurrent_state.high if updates_high else recurrent_state.low
        update_halting = tracks_gradients and updates_high
        halting_update = self._apply_halting(
            recurrent_state,
            output_state,
            previous_hidden,
            update_halting,
            observe_transition,
        )
        return recurrent_state.next_state_from_output(
            output_state,
            halting_update,
            updates_high=updates_high,
            high_initial=self.high_initial,
            low_initial=self.low_initial,
        )
