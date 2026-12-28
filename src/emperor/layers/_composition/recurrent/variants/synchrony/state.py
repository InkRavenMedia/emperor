from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class PairStatistics:
    numerator: Tensor
    mass: Tensor

    def normalized(self) -> Tensor:
        return self.numerator / self.mass.sqrt()

    def detach(self) -> Self:
        return replace(self, numerator=self.numerator.detach(), mass=self.mass.detach())


@dataclass(frozen=True, kw_only=True)
class SynchronyState(StandardRecurrentState):
    history: Tensor
    activation: Tensor
    action_stats: PairStatistics | None
    answer_stats: PairStatistics
    padding: Tensor | None

    def detach(self) -> Self:
        return replace(
            super().detach(),
            history=self.history.detach(),
            activation=self.activation.detach(),
            action_stats=None
            if self.action_stats is None
            else self.action_stats.detach(),
            answer_stats=self.answer_stats.detach(),
        )


@dataclass(kw_only=True)
class SynchronyOutput(LayerState):
    history: Tensor
    activation: Tensor
    action_stats: PairStatistics
    answer_stats: PairStatistics

    def detach_recurrent_context(self) -> Self:
        return replace(
            self,
            history=self.history.detach(),
            activation=self.activation.detach(),
            action_stats=self.action_stats.detach(),
            answer_stats=self.answer_stats.detach(),
        )
