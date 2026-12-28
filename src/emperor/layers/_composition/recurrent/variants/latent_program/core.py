from typing import cast

from emperor.layers._composition.recurrent.validation.latent_program import (
    LatentProgramValidator,
)
from emperor.layers._composition.recurrent.variants.latent_program.config import (
    LatentProgramRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.latent_program.step import (
    LatentProgramStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class LatentProgramRecurrent(RecurrentLayer):
    VALIDATOR = LatentProgramValidator

    def _build_step(self) -> LatentProgramStep:
        return LatentProgramStep(cast(LatentProgramRecurrentConfig, self.cfg))
