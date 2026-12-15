"""Weighted single-route continuation for whole encoder sequences."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.layers import LayerState
from emperor.neuron._cluster.routing.sequence_halting import SequenceHalting
from emperor.neuron._trace import NeuronClusterTraceStep

if TYPE_CHECKING:
    from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens
    from emperor.neuron._cluster.routing.sequence_visits import (
        SequenceBranches,
        SequenceVisits,
    )
    from emperor.transformer import TransformerEncoderLayerState


@dataclass
class LearnedSequence:
    """Track one winning continuation and its weighted branch output per sequence."""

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
        tokens, probabilities, coordinates, loss = visits.enter(state)
        history = [tokens] if visits.history_enabled else []
        rows = torch.arange(tokens.hidden.size(0), device=tokens.hidden.device)
        active = torch.ones_like(rows, dtype=torch.bool)
        path = cls(tokens, tokens, active, torch.zeros_like(active))
        halting = SequenceHalting(
            visits.owner.halting_model,
            visits.owner.cfg.stopping_config,
            visits.owner.training,
        )
        steps: list[NeuronClusterTraceStep] = []

        hop = 0
        while True:
            branches = visits.process(path.tokens, coordinates, path.active, history)
            path.raw = path.__mix_branches(branches, probabilities)
            loss = LayerState.sum_losses(loss, branches.loss)
            winner = probabilities.argmax(dim=1)
            halted = path.__advance(
                branches,
                branches.valid[rows, winner],
                halting,
                hop == visits.owner.max_steps,
            )
            if visits.history_enabled:
                history.append(path.raw)
            if return_trace:
                steps.append(
                    NeuronClusterTraceStep.capture(
                        probabilities,
                        coordinates,
                        branches.valid,
                        branches.escapes,
                        winner,
                        halted,
                        path.active,
                    )
                )
            if hop == visits.owner.max_steps or not path.active.any():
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
        loss = visits.context.add_routing_loss(LayerState.sum_losses(loss, ponder))
        return replace(tokens.state(), loss=loss), steps

    def __advance(
        self,
        branches: SequenceBranches,
        winning_valid: Tensor,
        halting: SequenceHalting,
        final_step: bool,
    ) -> Tensor:
        self.escaped = self.escaped | (self.active & ~winning_valid)
        continuation = halting.update(
            self.raw, branches.valid.any(dim=1), final_step=final_step
        )
        # A winning escape leaves with this round's mixed output.
        self.tokens = replace(
            self.raw,
            hidden=torch.where(
                self.escaped[:, None, None], self.raw.hidden, continuation.hidden
            ),
        )
        halted = halting.halt_mask(self.tokens)
        self.active = self.active & winning_valid & ~halted
        return halted

    def __mix_branches(
        self,
        branches: SequenceBranches,
        probabilities: Tensor,
    ) -> SequenceTokens:
        width = branches.output_length(self.tokens)
        source = self.tokens.pad_to(width)
        # Escaping branches relay their input. Finished sequences keep their last result.
        relay = (probabilities * branches.escapes).sum(dim=1)
        relay = torch.where(self.active, relay, torch.ones_like(relay))
        hidden = source.hidden * relay[:, None, None]
        padding = source.padding
        for branch in branches.outputs:
            output = branch.tokens.pad_to(width)
            weighted = (
                output.hidden * probabilities[branch.rows, branch.slots, None, None]
            )
            dtype = torch.promote_types(hidden.dtype, weighted.dtype)
            hidden = hidden.to(dtype).index_add(0, branch.rows, weighted.to(dtype))
            # A slot is valid if the source or any evaluated branch supplied a token.
            indices = branch.rows[:, None].expand_as(output.padding)
            padding = padding.scatter_reduce(0, indices, output.padding, reduce="amin")
        return replace(source, hidden=hidden, padding=padding)
