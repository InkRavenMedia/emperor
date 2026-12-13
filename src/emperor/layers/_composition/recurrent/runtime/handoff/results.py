from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.state import RecurrentState


def accumulate_caller_loss_once(
    caller_loss: torch.Tensor | None,
    recurrent_result: LayerState,
) -> LayerState:
    return replace(
        recurrent_result,
        loss=LayerState.sum_losses(caller_loss, recurrent_result.loss),
    )


def blend_recurrent_branch_results(
    source: LayerState,
    target: LayerState,
    transition_weight: float,
    *,
    common_prefix: RecurrentState | None = None,
) -> LayerState:
    context = source if transition_weight == 0 else target
    hidden = blend_recurrent_branch_hidden(source, target, transition_weight)
    # In a nested handoff the entire source branch is the target's prefix.
    common_loss = source.loss if common_prefix is None else common_prefix.branch_loss
    loss = blend_recurrent_branch_losses(
        common_loss, source.loss, target.loss, transition_weight
    )
    return replace(context, hidden=hidden, loss=loss)


def blend_recurrent_branch_hidden(
    source: LayerState,
    target: LayerState,
    transition_weight: float,
) -> torch.Tensor:
    if transition_weight == 0.0:
        return source.hidden
    if transition_weight == 1.0:
        return target.hidden
    aligned_source = target.align_recurrent_hidden(source.hidden, source_state=source)
    return (
        1.0 - transition_weight
    ) * aligned_source + transition_weight * target.hidden


def blend_recurrent_branch_losses(
    common_loss: torch.Tensor | None,
    source_loss: torch.Tensor | None,
    target_loss: torch.Tensor | None,
    transition_weight: float,
) -> torch.Tensor | None:
    if transition_weight == 0.0:
        return source_loss
    if transition_weight == 1.0:
        return target_loss

    blended_loss = common_loss
    for branch_loss, branch_weight in (
        (source_loss, 1.0 - transition_weight),
        (target_loss, transition_weight),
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
