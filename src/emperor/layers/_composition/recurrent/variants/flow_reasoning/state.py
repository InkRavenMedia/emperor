from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Self

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(kw_only=True)
class FlowReasoningLayerState(LayerState):
    """Problem features and optional public evidence for an aligned categorical answer."""

    initial_noise: Tensor | None = None
    known_ids: Tensor | None = None
    known_mask: Tensor | None = None
    key_padding_mask: Tensor | None = None
    solution_field: Tensor | None = field(default=None, repr=False)
    solution_probabilities: Tensor | None = field(default=None, repr=False)

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, FlowReasoningLayerState):
            self.solution_field = context.solution_field
            self.solution_probabilities = context.solution_probabilities


@dataclass(frozen=True, kw_only=True)
class FlowReasoningState(StandardRecurrentState):
    """One branch's aligned answer, with padding and clues excluded from transport."""

    solution_field: Tensor
    solution_probabilities: Tensor
    batch_axis: int
    known_mask: Tensor | None
    known_values: Tensor | None
    padding: Tensor | None

    def clamp(self, values: Tensor) -> Tensor:
        if self.known_mask is not None and self.known_values is not None:
            values = self.known_values.where(self.known_mask.unsqueeze(-1), values)
        if self.padding is not None:
            values = values.masked_fill(self.padding.unsqueeze(-1), 0)
        return values

    def detach(self) -> Self:
        return replace(
            super().detach(),
            solution_field=self.solution_field.detach(),
            solution_probabilities=self.solution_probabilities.detach(),
        )
