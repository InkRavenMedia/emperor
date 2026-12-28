from __future__ import annotations

from emperor.config import ConfigBase
from emperor.layers._composition.recurrent.base import RecurrentCompositionAbstract
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
from emperor.layers._composition.recurrent.runtime.handoff import RecurrentDepthHandoff
from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
    RecurrentIterationSchedule,
)
from emperor.layers._composition.recurrent.validation import RecurrentLayerValidator
from emperor.layers._composition.recurrent.variants.standard.step import (
    StandardRecurrentStep,
)
from emperor.layers._state import LayerState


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
        self.cfg = self.cfg.with_defaults()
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
        return self.handoff.run(state, runtime_modules=self.modules)
