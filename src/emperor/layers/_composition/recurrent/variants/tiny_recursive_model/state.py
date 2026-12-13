from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from torch import Tensor

from emperor.layers._composition.recurrent.state import (
    RecurrentState,
)
from emperor.layers._pipeline.delegates import LayerHaltingDelegate
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from emperor.halting import HaltingStateBase


@dataclass(frozen=True, kw_only=True)
class TinyRecursiveModelState(RecurrentState):
    answer: Tensor
    latent: Tensor
    initial_loss: Tensor | None
    auxiliary_losses: tuple[Tensor, ...]

    @property
    def output_hidden(self) -> Tensor:
        return self.answer

    @property
    def branch_loss(self) -> Tensor | None:
        return LayerState.sum_losses(self.initial_loss, *self.auxiliary_losses)

    def next_state_from_output(
        self,
        output_state: LayerState,
        halting_update: tuple[HaltingStateBase | None, Tensor],
        *,
        updates_answer: bool,
        answer_initial: Tensor,
        latent_initial: Tensor,
    ) -> Self:
        halting_state, output_hidden = halting_update
        auxiliary_losses = self._append_auxiliary_loss(
            self.auxiliary_losses, output_state.loss
        )
        context_state = replace(output_state, hidden=output_hidden)
        answer = context_state.align_recurrent_hidden(
            self.answer, initial=answer_initial, source_state=self.context_state
        )
        latent = context_state.align_recurrent_hidden(
            self.latent, initial=latent_initial, source_state=self.context_state
        )
        if updates_answer:
            answer = output_hidden
        else:
            latent = output_hidden
        fixed_input = self.align_fixed_input(context_state)
        all_items_halted = LayerHaltingDelegate.all_items_halted(halting_state)
        return replace(
            self,
            answer=answer,
            latent=latent,
            context_state=context_state,
            fixed_input=fixed_input,
            auxiliary_losses=auxiliary_losses,
            transition_index=self.transition_index + 1,
            halting_state=halting_state,
            all_items_halted=all_items_halted,
        )

    def detach(self) -> Self:
        return replace(
            self,
            answer=self.answer.detach(),
            latent=self.latent.detach(),
            context_state=self.context_state.detach_recurrent_context(),
        )
