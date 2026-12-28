from typing import cast

from emperor.layers._composition.recurrent.validation.append_only_thought import (
    AppendOnlyThoughtValidator,
)
from emperor.layers._composition.recurrent.variants.append_only_thought.config import (
    AppendOnlyThoughtRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.append_only_thought.step import (
    AppendOnlyThoughtStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class AppendOnlyThoughtRecurrent(RecurrentLayer):
    VALIDATOR = AppendOnlyThoughtValidator

    def _build_step(self) -> AppendOnlyThoughtStep:
        return AppendOnlyThoughtStep(cast(AppendOnlyThoughtRecurrentConfig, self.cfg))
