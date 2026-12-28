from typing import cast

from emperor.layers._composition.recurrent.validation.segment_memory import (
    SegmentMemoryValidator,
)
from emperor.layers._composition.recurrent.variants.segment_memory.config import (
    SegmentMemoryRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.segment_memory.step import (
    SegmentMemoryStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class SegmentMemoryRecurrent(RecurrentLayer):
    VALIDATOR = SegmentMemoryValidator

    def _build_step(self) -> SegmentMemoryStep:
        return SegmentMemoryStep(cast(SegmentMemoryRecurrentConfig, self.cfg))
