from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.nn.functional import normalize

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.latent_tree import (
    LatentTreeValidator,
)
from emperor.layers._composition.recurrent.variants.latent_tree.state import (
    LatentTreeLayerState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._state import LayerState, MaskedSequenceLayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.latent_tree.config import (
        LatentTreeRecurrentConfig,
    )
    from emperor.layers._composition.recurrent.variants.standard.state import (
        StandardRecurrentState,
    )


class LatentTreeStep(ReasoningStep):
    """Expand one breadth-first tree and reduce it to one answer event."""

    VALIDATOR = LatentTreeValidator

    def __init__(self, cfg: LatentTreeRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.depth = cfg.tree_depth
        self.actions = cfg.action_count
        self.nodes = cfg.bounded_node_count()
        self.max_elements = cfg.max_tree_elements
        self.discount = cfg.discount
        self.backup_mix = cfg.backup_mix
        self.residual_transition = cfg.residual_transition_flag
        self.normalize_latents = cfg.normalize_latents_flag
        self.action = RecurrentProjection(
            cfg.action_config, width, self.actions * width
        )
        self.reward = RecurrentProjection(cfg.reward_config, width, self.actions)
        self.value = RecurrentProjection(cfg.value_config, width, 1)
        self.readout = RecurrentProjection(cfg.readout_config, self.actions, width)

    def backup(self, rewards: tuple[Tensor, ...], values: tuple[Tensor, ...]) -> Tensor:
        """Reduce [...,parent,action] rewards and [...,child] values to root Q."""
        descendants = values[-1]
        for level in range(self.depth - 1, 0, -1):
            q = rewards[level] + self.discount * descendants.reshape_as(rewards[level])
            expectation = (q.softmax(-1) * q).sum(-1)
            descendants = (1 - self.backup_mix) * values[
                level - 1
            ] + self.backup_mix * expectation
        return rewards[0].squeeze(-2) + self.discount * descendants

    def _normalize(self, hidden: Tensor) -> Tensor:
        if not self.normalize_latents:
            return hidden
        return normalize(hidden, dim=-1, eps=max(1e-12, torch.finfo(hidden.dtype).tiny))

    def _children(self, parent: Tensor, processing: Tensor) -> Tensor:
        actions = self.action(parent).unflatten(-1, (self.actions, parent.size(-1)))
        update = processing.tanh().unsqueeze(-2) + actions.tanh()
        if self.residual_transition:
            update = update + parent.unsqueeze(-2)
        return self._normalize(update)

    @staticmethod
    def _branch_input(state: StandardRecurrentState, parent: Tensor) -> LayerState:
        inputs = replace(state.layer_state_for_transition(parent.clone()), loss=None)
        if not isinstance(inputs, LatentTreeLayerState):
            return inputs
        # The public Q vector is an output only. Preserve padding in the
        # processor's masked input even for a typed planning caller.
        return MaskedSequenceLayerState(
            hidden=inputs.hidden,
            key_padding_mask=inputs.key_padding_mask,
            residual_state=inputs.residual_state,
        )

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> LayerState:
        current = recurrent_state.hidden
        axis = self._batch_axis(current)
        layout = RecurrentSequenceLayout(
            replace(recurrent_state.context_state, hidden=current.movedim(axis, 0))
        )
        cast(type[LatentTreeValidator], self.VALIDATOR).validate_frontier(
            current, self.nodes, self.max_elements, layout.requires_prefixes(False)
        )
        padding = layout.token_padding_mask()
        mask = None if padding is None else padding.movedim(0, axis).unsqueeze(-1)
        root = current if mask is None else current.masked_fill(mask, 0)
        frontier = self._normalize(root).unsqueeze(-2)
        successors = frontier
        rewards: list[Tensor] = []
        values: list[Tensor] = []
        loss = recurrent_state.loss
        for level in range(self.depth):
            rewards.append(self.reward(frontier))
            children: list[Tensor] = []
            # Keep the original batch and token axes intact for each parent.
            # A sibling never consumes another sibling's loss or private state.
            for parent in frontier.unbind(-2):
                inputs = self._branch_input(recurrent_state, parent)
                result = self.pipeline.process_recurrent_transition(
                    inputs,
                    run_model=self._run_block,
                    recurrent_state=recurrent_state,
                    previous_hidden=parent,
                    target_state=target_state,
                )
                loss = LayerState.sum_losses(loss, result.loss)
                children.append(self._children(parent, result.hidden))
            frontier = torch.cat(children, dim=-2)
            if mask is not None:
                frontier = frontier.masked_fill(mask.unsqueeze(-2), 0)
            if level == 0:
                successors = frontier
            values.append(self.value(frontier).squeeze(-1))
        q = self.backup(tuple(rewards), tuple(values))
        answer = self.readout(q) + (q.softmax(-1).unsqueeze(-1) * successors).sum(-2)
        if mask is not None:
            answer = answer.masked_fill(mask, 0)
            q = q.masked_fill(mask, 0)
        output = replace(
            recurrent_state.context_state, hidden=answer, loss=loss, halting_state=None
        )
        if isinstance(output, LatentTreeLayerState):
            output.action_values = q
        return output
