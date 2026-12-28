from typing import cast

from emperor.layers._composition.recurrent.validation.evolving_graph import (
    EvolvingGraphValidator,
)
from emperor.layers._composition.recurrent.variants.evolving_graph.config import (
    EvolvingGraphRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.evolving_graph.step import (
    EvolvingGraphStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class EvolvingGraphRecurrent(RecurrentLayer):
    VALIDATOR = EvolvingGraphValidator

    def _build_step(self) -> EvolvingGraphStep:
        return EvolvingGraphStep(cast(EvolvingGraphRecurrentConfig, self.cfg))
