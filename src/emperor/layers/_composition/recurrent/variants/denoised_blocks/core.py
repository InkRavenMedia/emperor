from typing import cast

from emperor.layers._composition.recurrent.validation.denoised_blocks import (
    DenoisedBlocksValidator,
)
from emperor.layers._composition.recurrent.variants.denoised_blocks.config import (
    DenoisedBlocksRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.denoised_blocks.step import (
    DenoisedBlocksStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class DenoisedBlocksRecurrent(RecurrentLayer):
    VALIDATOR = DenoisedBlocksValidator
    step: DenoisedBlocksStep

    def _build_step(self) -> DenoisedBlocksStep:
        return DenoisedBlocksStep(cast(DenoisedBlocksRecurrentConfig, self.cfg))
