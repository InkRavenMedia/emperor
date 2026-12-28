from typing import cast

from emperor.layers._composition.recurrent.validation.flow_reasoning import (
    FlowReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.flow_reasoning.config import (
    FlowReasoningRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.flow_reasoning.step import (
    FlowReasoningStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class FlowReasoningRecurrent(RecurrentLayer):
    VALIDATOR = FlowReasoningValidator
    step: FlowReasoningStep

    def _build_step(self) -> FlowReasoningStep:
        return FlowReasoningStep(cast(FlowReasoningRecurrentConfig, self.cfg))
