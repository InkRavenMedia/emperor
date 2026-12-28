from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class EquilibriumStatus:
    """Detached per-example stopping evidence, including the next step size."""

    residual: Tensor
    converged: Tensor
    exhausted: Tensor
    iterations: Tensor
    damping: Tensor
    best: Tensor
    failures: Tensor

    @property
    def finished(self) -> Tensor:
        return self.converged | self.exhausted


@dataclass
class FixedPointLayerState(LayerState):
    equilibrium: EquilibriumStatus | None = field(default=None, kw_only=True)

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, FixedPointLayerState):
            self.equilibrium = context.equilibrium


@dataclass(frozen=True, kw_only=True)
class FixedPointState(StandardRecurrentState):
    status: EquilibriumStatus
    padding: Tensor | None
