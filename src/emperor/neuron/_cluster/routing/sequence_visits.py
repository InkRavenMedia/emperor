from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.layers import LayerState
from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens
from emperor.neuron._cluster.routing.state import (
    CollectedRoutes,
    DestinationGroups,
    NeuronClusterRouteState,
)
from emperor.neuron._options import NeuronHaltingGranularityOptions
from emperor.supervision import SupervisionContext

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
class OccupiedBranch(SequenceBranch):
    neuron: Neuron


@dataclass(frozen=True)
class SequenceBranches:
    outputs: list[OccupiedBranch]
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
        self.__visit_index = 0

    def enter(
        self, state: TransformerEncoderLayerState, *, skip_empty: bool = False
    ) -> tuple[SequenceTokens, Tensor, Tensor, Tensor]:
        if self.owner.halting_granularity is NeuronHaltingGranularityOptions.TOKEN:
            SequenceTokens.VALIDATOR.validate_token_layout(state)
        tokens = SequenceTokens.from_state(
            state, preserve_positions=self.owner.sequence_preserve_positions
        )
        summary = tokens.summary()
        if skip_empty and (not summary.size(0) or tokens.padding.all(dim=1).any()):
            probabilities, coordinates, loss = self._enter_valid_rows(
                summary, (~tokens.padding).any(dim=1)
            )
        else:
            probabilities, coordinates, loss = self.routing.route_entry_input(
                summary, observe_routes=self.context.observe_routes
            )
        return (
            tokens,
            probabilities,
            coordinates,
            LayerState.sum_losses(loss, state.loss),
        )

    def _enter_valid_rows(
        self, summary: Tensor, valid: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Exclude padding-only images from the sampler's losses and route counts.
        rows = valid.nonzero(as_tuple=True)[0]
        batch = summary.size(0)
        if not rows.numel():
            width = self.owner.entry_sampler_config.top_k
            assert width is not None
            return (
                summary.new_zeros((batch, width)),
                summary.new_zeros((batch, width, 3), dtype=torch.long),
                summary.new_zeros(()),
            )
        weights, coordinates, loss = self.routing.route_entry_input(
            summary.index_select(0, rows), observe_routes=self.context.observe_routes
        )
        return (
            weights.new_zeros((batch, weights.size(1))).index_copy(0, rows, weights),
            coordinates.new_zeros((batch, *coordinates.shape[1:])).index_copy(
                0, rows, coordinates
            ),
            loss,
        )

    def depart(
        self,
        tokens: SequenceTokens,
        positions: Tensor,
        active: Tensor,
        escaped: Tensor,
        loss: Tensor,
        *,
        live: Tensor | None = None,
        prepare_gates: Callable[[list[int], Tensor, Tensor], Tensor] | None = None,
    ) -> CollectedRoutes:
        routes = NeuronClusterRouteState(
            hidden=tokens.summary(live),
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
        *,
        groups: DestinationGroups | None = None,
        live: Tensor | None = None,
    ) -> SequenceBranches:
        if groups is None:
            groups = self.routing.group_valid_process_calls(coordinates, active)
        scope = SupervisionContext.current()
        self.__visit_index += 1
        outputs: list[OccupiedBranch] = []
        loss = None
        for name, rows, slots in groups.indices(coordinates.device):
            neuron = self.owner.cluster[name]
            if self.context.usage is not None:
                self.context.usage.begin(neuron)
            incoming = tokens.rows(rows)
            if scope is None or self.owner.beam_width > 1:
                result = self.process_neuron(neuron, incoming)
            else:
                # The same Neuron can occupy a different top-k rank in each view.
                # Its identity, visit and original row identify a message.
                with scope.select_rows(rows, self.__visit_index):
                    result = self.process_neuron(neuron, incoming)
            updates = live.index_select(0, rows) if live is not None else None
            if updates is not None and self.history_enabled:
                # The residual query sees the last raw value of a frozen token.
                result = replace(
                    result,
                    hidden=torch.where(
                        updates[..., None], result.hidden, incoming.hidden
                    ),
                )
            result = SequenceTokens.read_history(neuron, result, history, rows)
            if updates is None:
                output = SequenceTokens.from_state(
                    result, preserve_positions=tokens.preserve_positions
                )
            else:
                # Mask before multiplying by route probabilities. Even a zero
                # upstream derivative times a nonfinite proposal can be NaN.
                output = incoming.update_live(result.hidden, updates)
            outputs.append(OccupiedBranch(rows, slots, output, neuron))
            loss = LayerState.sum_losses(loss, result.loss)
            self.routing.record_routed_training_call(neuron)
            self.context.called_neuron_names.add(name)
        return SequenceBranches(outputs, groups.valid, groups.escapes, loss)

    def process_neuron(
        self, neuron: Neuron, incoming: SequenceTokens
    ) -> TransformerEncoderLayerState:
        with self.routing.routed_processing_context():
            result = neuron(incoming.state())
            if self.owner.halting_granularity is NeuronHaltingGranularityOptions.TOKEN:
                SequenceTokens.VALIDATOR.validate_token_layout(result, incoming)
            result = incoming.restore_expanded_positions(result)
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
