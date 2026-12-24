from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from torch import Tensor

from emperor.layers._composition.recurrent.base import RecurrentCompositionAbstract
from emperor.layers._composition.recurrent.runtime.handoff import RecurrentDepthHandoff
from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
    RecurrentBranchExecutionPlan,
    RecurrentIterationSchedule,
)
from emperor.layers._composition.recurrent.validation import (
    TinyRecursiveModelRecurrentValidator,
)
from emperor.layers._composition.recurrent.variants.tiny_recursive_model.step import (
    TinyRecursiveModelStep,
)
from emperor.nn import ForwardSchedule

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.layers._composition.recurrent.config import (
        TinyRecursiveModelRecurrentConfig,
    )
    from emperor.layers._state import LayerState


class TinyRecursiveModelRecurrent(RecurrentCompositionAbstract):
    VALIDATOR = TinyRecursiveModelRecurrentValidator
    _STEP_OWNED_NAMES = ("pipeline", "block_model")
    supports_recurrent_diagnostics = True

    if TYPE_CHECKING:
        answer_initial: Tensor
        latent_initial: Tensor

    def __init__(
        self,
        cfg: TinyRecursiveModelRecurrentConfig,
        overrides: TinyRecursiveModelRecurrentConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        self.cfg: TinyRecursiveModelRecurrentConfig
        self.recurrent_iteration_schedule = RecurrentIterationSchedule(self.cfg)
        self.block_config: ConfigBase = self.cfg.block_config
        self.answer_update_count: int = self.cfg.answer_update_count
        self.initialization_standard_deviation: float = (
            self.cfg.initialization_standard_deviation
        )

        self.step = self.__build_step()
        self.requires_sequence_input = self.step.requires_sequence_input
        self.VALIDATOR.HALTING_VALIDATOR.warn_if_predictor_inactive(
            self.step.pipeline.halting.model,
            reachable_updates=self.recurrent_iteration_schedule.maximum_tracked_updates,
            owner_name=type(self.cfg).__name__,
        )
        self.latent_updates_per_answer_update = (
            self.step.latent_updates_per_answer_update
        )
        self.handoff = RecurrentDepthHandoff(
            self.step, self.recurrent_iteration_schedule
        )

    def __build_step(self) -> TinyRecursiveModelStep:
        return TinyRecursiveModelStep(
            cfg=self.cfg,
            register_initial_buffer=self.__register_initial_buffer,
            get_buffer=self.get_buffer,
        )

    def __register_initial_buffer(self, buffer_name: str) -> None:
        initial_buffer = self._new_recurrent_initial_buffer(
            self.initialization_standard_deviation
        )
        self.register_buffer(buffer_name, initial_buffer, persistent=True)

    def forward(self, state: LayerState) -> LayerState:
        self.VALIDATOR.validate_state(state, self.input_dim)
        self.validate_stopping_input(state)
        self.VALIDATOR.validate_initial_buffers(
            state.hidden,
            answer_initial=self.answer_initial,
            latent_initial=self.latent_initial,
            expected_feature_dim=self.output_dim,
        )

        with ForwardSchedule.once_per_recurrent_run():
            if self.recurrent_iteration_schedule.transitioning:
                return self.handoff.run_and_blend_depth_results(
                    state, runtime_modules=self.modules
                )
            updated_state = self.__run_recurrence_with_step_limit(state)
            self.recurrent_iteration_schedule.record_successful_forward()
            return updated_state

    def __run_recurrence_with_step_limit(self, state: LayerState) -> LayerState:
        recurrent_state = self.step.initialize_recurrent_state(state)
        if self.has_halting:
            recurrent_state = replace(
                recurrent_state,
                transition_limit=self.recurrent_iteration_schedule.active_transition_count,
            )
        while recurrent_state.has_active_step(
            self.recurrent_iteration_schedule.active_transition_count
        ):
            recurrent_state = recurrent_state.detach_at_gradient_boundary(
                self.recurrent_iteration_schedule.no_gradient_transition_count
            )
            tracks_gradients = recurrent_state.tracks_gradients(
                self.recurrent_iteration_schedule.no_gradient_transition_count
            )
            with RecurrentBranchExecutionPlan.gradient_context_for_step(
                tracks_gradients
            ):
                recurrent_state = self.step(recurrent_state, tracks_gradients)

        output_state = self.step.finalize(recurrent_state)
        return state.commit_recurrent_output(output_state)
