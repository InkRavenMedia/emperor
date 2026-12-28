from dataclasses import dataclass

from torch import Tensor

from emperor.layers._composition.recurrent.variants.standard import (
    StandardRecurrentState,
)


@dataclass(frozen=True, kw_only=True)
class EnergyDescentState(StandardRecurrentState):
    padding: Tensor | None
