from dataclasses import dataclass

from torch import Tensor

from emperor.layers._composition.recurrent.variants.standard import (
    StandardRecurrentState,
)


@dataclass(frozen=True, kw_only=True)
class EnergyDescentState(StandardRecurrentState):
    """Padding follows the input layout and stays fixed throughout the descent."""

    padding: Tensor | None
