from typing import cast

from emperor.layers._composition.recurrent.validation.predictive_correction import (
    PredictiveCorrectionValidator,
)
from emperor.layers._composition.recurrent.variants.predictive_correction.config import (
    PredictiveCorrectionRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.predictive_correction.step import (
    PredictiveCorrectionStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class PredictiveCorrectionRecurrent(RecurrentLayer):
    VALIDATOR = PredictiveCorrectionValidator

    def _build_step(self) -> PredictiveCorrectionStep:
        return PredictiveCorrectionStep(
            cast(PredictiveCorrectionRecurrentConfig, self.cfg)
        )
