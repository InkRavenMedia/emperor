from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor, nn

from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from emperor.halting import HaltingStateBase
    from emperor.layers._composition.residual.base import ResidualState


@dataclass(frozen=True, kw_only=True)
class RecurrentState(ABC):
    fixed_input: Tensor
    context_state: LayerState
    transition_index: int
    fixed_input_source: LayerState | None = None
    halting_state: HaltingStateBase | None = None
    all_items_halted: bool = False
    transition_limit: int | None = None
    residual_state: ResidualState | None = None

    @property
    @abstractmethod
    def output_hidden(self) -> Tensor:
        pass

    @property
    @abstractmethod
    def branch_loss(self) -> Tensor | None:
        pass

    def start_gradient_suffix(self) -> Self:
        detached = self.detach()
        source = self.fixed_input_source
        if source is None or self.fixed_input is source.hidden:
            return detached
        # A layout change gathers the fixed stream under no_grad in the prefix.
        # Rebuild just that gather from the original positions, once per branch.
        fixed_input = detached.context_state.align_recurrent_hidden(
            source.hidden, source_state=source
        )
        return replace(detached, fixed_input=fixed_input)

    def layer_state_for_transition(self, transition_input: Tensor) -> LayerState:
        return replace(
            self.context_state, hidden=transition_input, loss=None, halting_state=None
        )

    def align_fixed_input(self, output_state: LayerState) -> Tensor:
        return output_state.align_recurrent_hidden(
            self.fixed_input, source_state=self.context_state
        )

    def with_forked_residual_state(self, residual_state: ResidualState | None) -> Self:
        return replace(self, residual_state=residual_state)

    @abstractmethod
    def detach(self) -> Self:
        pass

    @staticmethod
    def new_initial_buffer(output_dim: int, standard_deviation: float) -> Tensor:
        initial_buffer = torch.empty(output_dim)
        if standard_deviation == 0:
            return initial_buffer.zero_()
        return nn.init.trunc_normal_(
            initial_buffer,
            mean=0.0,
            std=standard_deviation,
            a=-2.0 * standard_deviation,
            b=2.0 * standard_deviation,
        )

    @staticmethod
    def _append_auxiliary_loss(
        losses: tuple[Tensor, ...], output_loss: Tensor | None
    ) -> tuple[Tensor, ...]:
        if output_loss is None:
            return losses
        loss = LayerState.reduce_auxiliary_loss(output_loss)
        # A block may return a scalar Parameter directly, even under no_grad.
        return (*losses, loss if torch.is_grad_enabled() else loss.detach())
