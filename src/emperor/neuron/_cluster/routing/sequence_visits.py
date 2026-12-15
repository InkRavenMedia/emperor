"""Entry, departure and grouped processing shared by learned sequence routes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.layers import LayerState
from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens
from emperor.neuron._cluster.routing.state import (
    CollectedRoutes,
    NeuronClusterRouteState,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.routing.delegate import ClusterRoutingDelegate
    from emperor.neuron._cluster.routing.state import NeuronClusterForwardContext
    from emperor.neuron._neuron.core import Neuron
    from emperor.transformer import TransformerEncoderLayerState


@dataclass(frozen=True)
class SequenceBranch:
    rows: Tensor
    slots: Tensor
    tokens: SequenceTokens


@dataclass(frozen=True)
class SequenceBranches:
    outputs: list[SequenceBranch]
    valid: Tensor
    escapes: Tensor
    loss: Tensor | None

    def output_length(self, source: SequenceTokens) -> int:
        return max(
            [
                source.hidden.size(1),
                *(branch.tokens.hidden.size(1) for branch in self.outputs),
            ]
        )


class SequenceVisits:
    """Evaluate every selected branch before the traversal decides which to retain."""

    def __init__(
        self,
        owner: NeuronCluster,
        routing: ClusterRoutingDelegate,
        context: NeuronClusterForwardContext,
    ) -> None:
        self.owner = owner
        self.routing = routing
        self.context = context
        self.history_enabled = owner.neuron_config.sequence_residual_config is not None

    def enter(
        self, state: TransformerEncoderLayerState
    ) -> tuple[SequenceTokens, Tensor, Tensor, Tensor]:
        tokens = SequenceTokens.from_state(
            state, preserve_positions=self.owner.sequence_preserve_positions
        )
        probabilities, coordinates, loss = self.routing.route_entry_input(
            tokens.summary(), observe_routes=self.context.observe_routes
        )
        return (
            tokens,
            probabilities,
            coordinates,
            LayerState.sum_losses(loss, state.loss),
        )

    def depart(
        self,
        tokens: SequenceTokens,
        positions: Tensor,
        active: Tensor,
        escaped: Tensor,
        loss: Tensor,
        *,
        prepare_gates: Callable[[list[int], Tensor, Tensor], Tensor] | None = None,
    ) -> CollectedRoutes:
        routes = NeuronClusterRouteState(
            hidden=tokens.summary(),
            positions=positions,
            active_mask=active,
            escaped_mask=escaped,
            final_mask=~active,
            halting_state=None,
            loss=loss,
        )
        return self.routing.collect_routes(
            routes,
            active,
            observe_routes=self.context.observe_routes,
            prepare_gates=prepare_gates,
        )

    def process(
        self,
        tokens: SequenceTokens,
        coordinates: Tensor,
        active: Tensor,
        history: list[SequenceTokens],
    ) -> SequenceBranches:
        groups, valid, escapes = self.routing.group_valid_process_calls(
            coordinates, active
        )
        outputs: list[SequenceBranch] = []
        loss = None
        for name, selections in groups.items():
            rows, slots = torch.tensor(selections, device=coordinates.device).unbind(
                dim=1
            )
            neuron = self.owner.cluster[name]
            incoming = tokens.rows(rows)
            result = self.process_neuron(neuron, incoming)
            result = SequenceTokens.read_history(neuron, result, history, rows)
            output = SequenceTokens.from_state(
                result, preserve_positions=tokens.preserve_positions
            )
            outputs.append(SequenceBranch(rows, slots, output))
            loss = LayerState.sum_losses(loss, result.loss)
            self.routing.record_routed_training_call(neuron)
            self.context.called_neuron_names.add(name)
        return SequenceBranches(outputs, valid, escapes, loss)

    def process_neuron(
        self, neuron: Neuron, incoming: SequenceTokens
    ) -> TransformerEncoderLayerState:
        with self.routing.routed_processing_context():
            result = incoming.restore_expanded_positions(neuron(incoming.state()))
        if self.routing.local_maturity_enabled:
            hidden = self.routing.blend_birth_parent_output(
                neuron,
                result.hidden,
                incoming.process_birth_parent,
            )
        elif self.owner.growth_warmup_steps is not None:
            hidden = self.routing.blend_warming_up_neuron_output(
                neuron,
                incoming.pad_to(result.hidden.size(1)).hidden,
                result.hidden,
            )
        else:
            return result
        return replace(result, hidden=hidden)
