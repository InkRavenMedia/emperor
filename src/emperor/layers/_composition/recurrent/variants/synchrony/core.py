from typing import cast

from emperor.layers._composition.recurrent.validation.synchrony import (
    SynchronyValidator,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer
from emperor.layers._composition.recurrent.variants.synchrony.config import (
    SynchronyRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.synchrony.step import (
    SynchronyStep,
)


class SynchronyRecurrent(RecurrentLayer):
    VALIDATOR = SynchronyValidator

    def _build_step(self) -> SynchronyStep:
        return SynchronyStep(cast(SynchronyRecurrentConfig, self.cfg))
