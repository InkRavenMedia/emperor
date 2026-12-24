from __future__ import annotations

from dataclasses import replace

from emperor.config import ConfigBase
from emperor.layers._composition.recurrent.base import RecurrentCompositionAbstract
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
from emperor.layers._composition.recurrent.runtime.handoff import RecurrentDepthHandoff
from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
    RecurrentBranchExecutionPlan,
    RecurrentIterationSchedule,
)
from emperor.layers._composition.recurrent.validation import RecurrentLayerValidator
from emperor.layers._composition.recurrent.variants.standard.step import (
    StandardRecurrentStep,
)
from emperor.layers._state import LayerState
from emperor.nn import ForwardSchedule


class RecurrentLayer(RecurrentCompositionAbstract):
    VALIDATOR = RecurrentLayerValidator
    _STEP_OWNED_NAMES = ("pipeline", "block_model")
    supports_recurrent_diagnostics = True

    def __init__(
        self,
        cfg: RecurrentLayerConfig,
        overrides: RecurrentLayerConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        self.cfg: RecurrentLayerConfig
        self.recurrent_iteration_schedule = RecurrentIterationSchedule(self.cfg)
        self.max_steps: int = self.cfg.max_steps
        self.block_config: ConfigBase = self.cfg.block_config

        self.step = self._build_step()
        self.requires_sequence_input = self.step.requires_sequence_input
        self.VALIDATOR.HALTING_VALIDATOR.warn_if_predictor_inactive(
            self.step.pipeline.halting.model,
            reachable_updates=self.recurrent_iteration_schedule.maximum_tracked_updates,
            owner_name=type(self.cfg).__name__,
        )
        self.reinject_original_hidden_flag: bool = self.step.reinject_original_hidden
        self.handoff = RecurrentDepthHandoff(
            self.step, self.recurrent_iteration_schedule
        )

    def _build_step(self) -> StandardRecurrentStep:
        return StandardRecurrentStep(self.cfg)

    def forward(self, state: LayerState) -> LayerState:
        self.VALIDATOR.validate_state(state, self.input_dim)
        self.validate_stopping_input(state)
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
