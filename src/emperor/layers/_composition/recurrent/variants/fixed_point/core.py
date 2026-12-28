from typing import cast

from emperor.layers._composition.recurrent.validation.fixed_point import (
    FixedPointValidator,
)
from emperor.layers._composition.recurrent.variants.fixed_point.config import (
    FixedPointRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.fixed_point.step import (
    FixedPointStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class FixedPointRecurrent(RecurrentLayer):
    VALIDATOR = FixedPointValidator

    def _build_step(self) -> FixedPointStep:
        return FixedPointStep(cast(FixedPointRecurrentConfig, self.cfg))
