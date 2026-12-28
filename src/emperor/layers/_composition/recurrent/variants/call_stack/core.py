from typing import cast

from emperor.layers._composition.recurrent.validation.call_stack import (
    CallStackValidator,
)
from emperor.layers._composition.recurrent.variants.call_stack.config import (
    CallStackRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.call_stack.step import CallStackStep
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class CallStackRecurrent(RecurrentLayer):
    VALIDATOR = CallStackValidator

    def _build_step(self) -> CallStackStep:
        return CallStackStep(cast(CallStackRecurrentConfig, self.cfg))
