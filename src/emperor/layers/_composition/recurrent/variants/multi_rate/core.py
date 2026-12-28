from typing import cast

from emperor.layers._composition.recurrent.validation.multi_rate import (
    MultiRateValidator,
)
from emperor.layers._composition.recurrent.variants.multi_rate.config import (
    MultiRateRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.multi_rate.step import MultiRateStep
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class MultiRateRecurrent(RecurrentLayer):
    VALIDATOR = MultiRateValidator

    def _build_step(self) -> MultiRateStep:
        return MultiRateStep(cast(MultiRateRecurrentConfig, self.cfg))
