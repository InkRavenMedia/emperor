"""Weighted single-route continuation for whole encoder sequences."""

from __future__ import annotations

from dataclasses import replace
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


def route_learned_sequence(
    visits: SequenceVisits,
    state: TransformerEncoderLayerState,
    return_trace: bool,
) -> tuple[TransformerEncoderLayerState, list[NeuronClusterTraceStep]]:
    tokens, probabilities, coordinates, loss = visits.enter(state)
    history = [tokens] if visits.history_enabled else []
    rows = torch.arange(tokens.hidden.size(0), device=tokens.hidden.device)
    active = torch.ones_like(rows, dtype=torch.bool)
    escaped = torch.zeros_like(active)
    halting = SequenceHalting(visits.owner.halting_model)
    steps: list[NeuronClusterTraceStep] = []
    raw = tokens

    hop = 0
    while True:
        branches = visits.process(tokens, coordinates, active, history)
        raw = _mix_branches(tokens, branches, probabilities, active)
        loss = LayerState.sum_losses(loss, branches.loss)
        winner = probabilities.argmax(dim=1)
        winning_valid = branches.valid[rows, winner]
        escaped = escaped | (active & ~winning_valid)
        continuation = halting.update(raw, branches.valid.any(dim=1))
        # A winning escape leaves with this round's mixed output.
        tokens = replace(
            raw,
            hidden=torch.where(escaped[:, None, None], raw.hidden, continuation.hidden),
        )
        halted = halting.halt_mask(tokens)
        active = active & winning_valid & ~halted
        if visits.history_enabled:
            history.append(raw)
        if return_trace:
            steps.append(
                NeuronClusterTraceStep.capture(
                    probabilities,
                    coordinates,
                    branches.valid,
                    branches.escapes,
                    winner,
                    halted,
                    active,
                )
            )
        if hop == visits.owner.max_steps or not active.any():
            break
        hop += 1
        routes = visits.depart(tokens, coordinates[rows, winner], active, escaped, loss)
        loss = routes.loss
        if routes.probabilities is None or routes.coordinates is None:
            break
        probabilities, coordinates, active = (
            routes.probabilities,
            routes.coordinates,
            routes.called_mask,
        )

    tokens, ponder = halting.finish(tokens, raw, escaped)
    loss = visits.context.add_routing_loss(LayerState.sum_losses(loss, ponder))
    return replace(tokens.state(), loss=loss), steps


def _mix_branches(
    tokens: SequenceTokens,
    branches: SequenceBranches,
    probabilities: Tensor,
    active: Tensor,
) -> SequenceTokens:
    width = branches.output_length(tokens)
    source = tokens.pad_to(width)
    # Escaping branches relay their input. Finished sequences keep their last result.
    relay = (probabilities * branches.escapes).sum(dim=1)
    relay = torch.where(active, relay, torch.ones_like(relay))
    hidden = source.hidden * relay[:, None, None]
    padding = source.padding
    for branch in branches.outputs:
        output = branch.tokens.pad_to(width)
        weighted = output.hidden * probabilities[branch.rows, branch.slots, None, None]
        dtype = torch.promote_types(hidden.dtype, weighted.dtype)
        hidden = hidden.to(dtype).index_add(0, branch.rows, weighted.to(dtype))
        # A slot is valid if the source or any evaluated branch supplied a token.
        indices = branch.rows[:, None].expand_as(output.padding)
        padding = padding.scatter_reduce(0, indices, output.padding, reduce="amin")
    return replace(source, hidden=hidden, padding=padding)
