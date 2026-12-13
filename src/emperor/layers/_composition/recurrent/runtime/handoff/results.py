from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.state import RecurrentState


@dataclass(frozen=True)
class RecurrentBranchBlend:
    """Combine the two depth results with one weight and one shared loss prefix."""

    transition_weight: float

    def combine(
        self,
        source: LayerState,
        target: LayerState,
        *,
        common_prefix: RecurrentState | None = None,
    ) -> LayerState:
        context = source if self.transition_weight == 0 else target
        hidden = self.__hidden(source, target)
        # In a nested handoff the entire source branch is the target's prefix.
        common_loss = (
            source.loss if common_prefix is None else common_prefix.branch_loss
        )
        loss = self.losses(common_loss, source.loss, target.loss)
        return replace(context, hidden=hidden, loss=loss)

    def __hidden(
        self,
        source: LayerState,
        target: LayerState,
    ) -> torch.Tensor:
        if self.transition_weight == 0.0:
            return source.hidden
        if self.transition_weight == 1.0:
            return target.hidden
        aligned_source = target.align_recurrent_hidden(
            source.hidden, source_state=source
        )
        return (
            1.0 - self.transition_weight
        ) * aligned_source + self.transition_weight * target.hidden

    def losses(
        self,
        common_loss: torch.Tensor | None,
        source_loss: torch.Tensor | None,
        target_loss: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.transition_weight == 0.0:
            return source_loss
        if self.transition_weight == 1.0:
            return target_loss

        blended_loss = common_loss
        for branch_loss, branch_weight in (
            (source_loss, 1.0 - self.transition_weight),
            (target_loss, self.transition_weight),
        ):
            if branch_loss is None:
                continue
            branch_loss_delta = (
                branch_loss if common_loss is None else branch_loss - common_loss
            )
            weighted_branch_loss_delta = branch_weight * branch_loss_delta
            blended_loss = (
                weighted_branch_loss_delta
                if blended_loss is None
                else blended_loss + weighted_branch_loss_delta
            )
        return blended_loss
