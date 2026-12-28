from dataclasses import dataclass, replace
from typing import Self

from torch import Tensor

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)


@dataclass(frozen=True, kw_only=True)
class MultiRateState(StandardRecurrentState):
    """Only hidden is public. Working retains all channels across updates."""

    working: Tensor
    rates: Tensor

    def detach(self) -> Self:
        return replace(super().detach(), working=self.working.detach())
