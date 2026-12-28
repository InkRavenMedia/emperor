from typing import cast

from emperor.layers._composition.recurrent.validation.latent_tree import (
    LatentTreeValidator,
)
from emperor.layers._composition.recurrent.variants.latent_tree.config import (
    LatentTreeRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.latent_tree.step import (
    LatentTreeStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class LatentTreeRecurrent(RecurrentLayer):
    VALIDATOR = LatentTreeValidator

    def _build_step(self) -> LatentTreeStep:
        return LatentTreeStep(cast(LatentTreeRecurrentConfig, self.cfg))
