from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.layers._composition.recurrent.base import RecurrentCompositionAbstract
from emperor.layers._composition.recurrent.runtime.handoff import RecurrentDepthHandoff
from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
    RecurrentIterationSchedule,
)
from emperor.layers._composition.recurrent.validation import (
    HierarchicalReasoningModelRecurrentValidator,
)
from emperor.layers._composition.recurrent.variants.hierarchical_reasoning_model.step import (
    HierarchicalReasoningModelStep,
)

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.layers._composition.recurrent.config import (
        HierarchicalReasoningModelRecurrentConfig,
    )
    from emperor.layers._state import LayerState


class HierarchicalReasoningModelRecurrent(RecurrentCompositionAbstract):
    VALIDATOR = HierarchicalReasoningModelRecurrentValidator
    _STEP_OWNED_NAMES = (
        "pipeline",
        "high_model",
        "low_model",
        "high_initial",
        "low_initial",
        "initialization_standard_deviation",
    )
    supports_recurrent_diagnostics = True

    def __init__(
        self,
        cfg: HierarchicalReasoningModelRecurrentConfig,
        overrides: HierarchicalReasoningModelRecurrentConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        self.cfg: HierarchicalReasoningModelRecurrentConfig
        self.recurrent_iteration_schedule = RecurrentIterationSchedule(self.cfg)
        self.high_block_config: ConfigBase = self.cfg.high_block_config
        self.low_block_config: ConfigBase = self.cfg.low_block_config
        self.high_cycles: int = self.cfg.high_cycles

        self.step = self.__build_step()
        self.requires_sequence_input = self.step.requires_sequence_input
        self.VALIDATOR.HALTING_VALIDATOR.warn_if_predictor_inactive(
            self.step.pipeline.halting.model,
            reachable_updates=self.recurrent_iteration_schedule.maximum_tracked_updates,
            owner_name=type(self.cfg).__name__,
        )
        self.low_cycles: int = self.step.low_cycles
        self.handoff = RecurrentDepthHandoff(
            self.step, self.recurrent_iteration_schedule
        )

    def __build_step(self) -> HierarchicalReasoningModelStep:
        return HierarchicalReasoningModelStep(self.cfg)

    def forward(self, state: LayerState) -> LayerState:
        self.VALIDATOR.validate_state(state, self.input_dim)
        self.validate_stopping_input(state)

        return self.handoff.run(state, runtime_modules=self.modules)
