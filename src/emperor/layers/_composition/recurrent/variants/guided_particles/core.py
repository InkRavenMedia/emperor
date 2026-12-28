from typing import cast

from emperor.layers._composition.recurrent.validation.guided_particles import (
    GuidedParticlesValidator,
)
from emperor.layers._composition.recurrent.variants.guided_particles.config import (
    GuidedParticlesRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.guided_particles.step import (
    GuidedParticlesStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class GuidedParticlesRecurrent(RecurrentLayer):
    VALIDATOR = GuidedParticlesValidator

    def _build_step(self) -> GuidedParticlesStep:
        return GuidedParticlesStep(cast(GuidedParticlesRecurrentConfig, self.cfg))
