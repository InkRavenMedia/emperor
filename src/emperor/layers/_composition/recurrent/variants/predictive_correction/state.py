from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, kw_only=True)
class PredictiveCorrectionState(StandardRecurrentState):
    """fixed_input is clamped evidence, lower and hidden are corrected levels."""

    lower: Tensor
    padding: Tensor | None

    def detach(self) -> Self:
        return replace(super().detach(), lower=self.lower.detach())


@dataclass(kw_only=True)
class CorrectionSweep(LayerState):
    lower: Tensor
    context: LayerState

    def detach_recurrent_context(self) -> Self:
        return replace(
            self,
            lower=self.lower.detach(),
            context=self.context.detach_recurrent_context(),
        )
