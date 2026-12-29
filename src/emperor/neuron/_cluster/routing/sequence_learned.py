from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.halting import AdaptiveComputationTimeConfig
from emperor.layers import LayerState
from emperor.neuron._cluster.routing.sequence_halting import (
    SequenceHalting,
    WinnerRouteACT,
)
from emperor.neuron._options import NeuronHaltingOwnerOptions
from emperor.neuron._trace import NeuronClusterTraceStep
from emperor.supervision import SupervisionContext

if TYPE_CHECKING:
    from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens
    from emperor.neuron._cluster.routing.sequence_visits import (
        SequenceBranches,
        SequenceVisits,
    )
    from emperor.transformer import TransformerEncoderLayerState


@dataclass
class LearnedSequence:
    tokens: SequenceTokens
    raw: SequenceTokens
    active: Tensor
    escaped: Tensor

    @classmethod
    def route(
        cls,
        visits: SequenceVisits,
        state: TransformerEncoderLayerState,
        return_trace: bool,
    ) -> tuple[TransformerEncoderLayerState, list[NeuronClusterTraceStep]]:
        owner = visits.owner
        winner_config = None
        if owner.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON:
            assert isinstance(owner.halting_config, AdaptiveComputationTimeConfig)
            winner_config = replace(owner.halting_config, input_dim=owner.input_dim)
        tokens, probabilities, coordinates, loss = visits.enter(
            state, skip_empty=winner_config is not None
        )
        history = [tokens] if visits.history_enabled else []
        rows = torch.arange(tokens.hidden.size(0), device=tokens.hidden.device)
        entry_active = (
            (~tokens.padding).any(dim=1)
            if winner_config is not None
            else torch.ones_like(rows, dtype=torch.bool)
        )
        path = cls(tokens, tokens, entry_active, torch.zeros_like(entry_active))
        halting = SequenceHalting(
            owner.halting_model, owner.cfg.stopping_config, owner.training
        )
        steps: list[NeuronClusterTraceStep] = []
        scope = SupervisionContext.current()

        logical = replace(state, loss=None)
        hop = 0
        while True:
            groups = visits.routing.group_valid_process_calls(coordinates, path.active)
            if owner.sequence_expansion is not None:
                logical = replace(
                    logical,
                    hidden=path.tokens.hidden,
                    key_padding_mask=path.tokens.key_padding_mask(),
                    loss=None,
                )
                compact = not logical.sequence_expansions
                owner.sequence_expansion.grow(
                    logical, hop + 1, path.active & groups.valid.any(1)
                )
                if compact and logical.sequence_expansions:
                    path.tokens.compact_history(history)
                    halting.compact_history(path.tokens)
                loss = LayerState.sum_losses(loss, logical.loss)
                path.tokens = type(path.tokens).from_state(
                    logical, preserve_positions=True
                )
            branches = visits.process(
                path.tokens, coordinates, path.active, history, groups=groups
            )
            path.raw = path.__mix_branches(branches, probabilities)
            if scope is not None and torch.is_grad_enabled():
                scope.mixture(path.raw.hidden, probabilities, branches.outputs)
            loss = LayerState.sum_losses(loss, branches.loss)
            winner = probabilities.argmax(dim=1)
            winning_valid = branches.valid[rows, winner]
            winner_act = (
                WinnerRouteACT(winner_config, branches, winner)
                if winner_config is not None
                else None
            )
            final_step = hop == owner.max_steps
            halted = path.__advance(
                branches, winning_valid, halting, final_step, winner_act
            )
            if visits.history_enabled:
                history.append(path.raw)
            if return_trace:
                masks = (
                    winner_act.trace_masks(halted, winning_valid)
                    if winner_act is not None
                    else {}
                )
                steps.append(
                    NeuronClusterTraceStep.capture(
                        probabilities,
                        coordinates,
                        branches.valid,
                        branches.escapes,
                        winner,
                        halted,
                        path.active,
                        **masks,
                    )
                )
            del branches, winner_act
            if final_step or not path.active.any():
                break
            hop += 1
            routes = visits.depart(
                path.tokens, coordinates[rows, winner], path.active, path.escaped, loss
            )
            loss = routes.loss
            if routes.probabilities is None or routes.coordinates is None:
                break
            probabilities, coordinates = routes.probabilities, routes.coordinates
            path.active = routes.called_mask

        tokens, ponder = halting.finish(path.tokens, path.raw, path.escaped)
        if scope is not None and scope.collect_cooperation:
            scope.observe("#cooperation", tokens.hidden.detach())
        loss = LayerState.sum_losses(loss, ponder)
        if winner_config is None or entry_active.any():
            loss = visits.context.add_routing_loss(loss)
        if owner.sequence_expansion is not None:
            return replace(
                logical,
                hidden=tokens.hidden,
                key_padding_mask=tokens.padding,
                loss=loss,
            ), steps
        return replace(tokens.state(), loss=loss), steps

    def __advance(
        self,
        branches: SequenceBranches,
        winning_valid: Tensor,
        halting: SequenceHalting,
        final_step: bool,
        winner_act: WinnerRouteACT | None,
    ) -> Tensor:
        self.escaped = self.escaped | (self.active & ~winning_valid)
        eligible = (
            branches.valid.any(dim=1)
            if halting.model is not None and halting.session is None
            else winning_valid
        )
        continuation = halting.update(
            self.raw,
            eligible,
            final_step=final_step,
            winners=winner_act,
        )
        self.tokens = self.raw.select_output(self.escaped, continuation)
        halted = halting.halt_mask(self.tokens)
        if winner_act is not None:
            # ACT marks invalid positions finished internally. An empty winner
            # or padding-only image must never be reported as a halt.
            halted = halted & ~self.escaped & (~self.raw.padding).any(dim=1)
        self.active = self.active & winning_valid & ~halted
        return halted

    def __mix_branches(
        self,
        branches: SequenceBranches,
        probabilities: Tensor,
    ) -> SequenceTokens:
        width = branches.output_length(self.tokens)
        source = self.tokens.pad_to(width)
        relay = (probabilities * branches.escapes).sum(dim=1)
        relay = torch.where(self.active, relay, torch.ones_like(relay))
        hidden = source.hidden * relay[:, None, None]
        if not branches.outputs:
            return replace(source, hidden=hidden)

        hidden = hidden.contiguous()
        padding = source.padding.to(torch.int32, memory_format=torch.contiguous_format)
        for branch in branches.outputs:
            output = branch.tokens.pad_to(width)
            weighted = (
                output.hidden * probabilities[branch.rows, branch.slots, None, None]
            )
            dtype = torch.promote_types(hidden.dtype, weighted.dtype)
            hidden = hidden.to(dtype).index_add_(0, branch.rows, weighted.to(dtype))
            indices = branch.rows[:, None].expand_as(output.padding)
            padding.scatter_reduce_(
                0, indices, output.padding.to(torch.int32), reduce="amin"
            )
        return replace(source, hidden=hidden, padding=padding.bool())
