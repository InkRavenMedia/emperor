from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from emperor.neuron._cluster.routing.sequence_beams import SequenceBeams
from emperor.neuron._cluster.routing.sequence_learned import LearnedSequence
from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens
from emperor.neuron._cluster.routing.sequence_visits import SequenceVisits
from emperor.neuron._options import NeuronSequenceRoutingOptions
from emperor.neuron._trace import NeuronClusterTrace, NeuronClusterTraceStep

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.routing.delegate import ClusterRoutingDelegate
    from emperor.neuron._cluster.routing.state import NeuronClusterForwardContext
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate
    from emperor.transformer import (
        TransformerDecoderLayerState,
        TransformerEncoderLayerState,
    )

    SequenceState = TransformerEncoderLayerState | TransformerDecoderLayerState


class SequenceRouting:
    def __init__(
        self,
        owner: NeuronCluster,
        routing: ClusterRoutingDelegate,
        topology: ClusterTopologyDelegate,
    ) -> None:
        self.owner = owner
        self.routing = routing
        self.topology = topology
        self.exit_coordinates: torch.Tensor | None = None
        self.exit_rounds: torch.Tensor | None = None

    def local_tensor(
        self,
        hidden: torch.Tensor,
        input_shape: tuple[int, ...],
        return_trace: bool,
        context: NeuronClusterForwardContext,
    ) -> tuple[torch.Tensor, torch.Tensor, NeuronClusterTrace | None]:
        visits = SequenceVisits(self.owner, self.routing, context)
        padding = hidden.new_zeros((hidden.size(0), 1), dtype=torch.bool)
        tokens = SequenceTokens(hidden.unsqueeze(1), padding, preserve_positions=True)
        output, loss, steps = self.__local(visits, tokens, None, return_trace)
        trace = self.trace(input_shape, steps) if return_trace else None
        return output.squeeze(1), loss, trace

    def run(
        self,
        state: SequenceState,
        return_trace: bool,
        context: NeuronClusterForwardContext,
    ) -> tuple[SequenceState, list[NeuronClusterTraceStep]]:
        from emperor.transformer import TransformerDecoderLayerState

        if state.hidden.ndim != 3 or state.hidden.shape[-1] != self.owner.input_dim:
            raise ValueError(
                "Sequence routing requires [batch, tokens, cluster input_dim]."
            )
        if isinstance(state, TransformerDecoderLayerState):
            self.__validate_decoder(state)
            return self.__sequential(state, return_trace, context)

        SequenceTokens.validate_masks(
            state.hidden, state.key_padding_mask, state.attention_mask
        )
        if self.owner.sequence_routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
            return self.__sequential(state, return_trace, context)
        visits = SequenceVisits(self.owner, self.routing, context)
        if self.owner.cfg.learning_config is not None:
            tokens = SequenceTokens.from_state(state, preserve_positions=True)
            hidden, loss, steps = self.__local(visits, tokens, state.loss, return_trace)
            result = tokens.state() if hidden.size(0) else state
            return replace(result, hidden=hidden, loss=loss), steps
        if self.owner.beam_width > 1:
            return SequenceBeams.route(visits, state), []
        return LearnedSequence.route(visits, state, return_trace)

    def __local(
        self,
        visits: SequenceVisits,
        tokens: SequenceTokens,
        loss: torch.Tensor | None,
        return_trace: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, list[NeuronClusterTraceStep]]:
        from emperor.neuron._cluster.routing.local_sequence import LocalSequence

        assert self.owner.cfg.learning_config is not None
        policy = self.owner.cfg.learning_config.exit.build_policy()
        from emperor.halting import StoppingSession

        session = StoppingSession.create(
            self.owner.cfg.stopping_config, self.owner.training
        )
        if session is not None:
            from .local_exit import PredictionExit

            policy = PredictionExit(
                session,
                self.owner.sequence_routing_mode is None,
                self.owner.max_steps + 1,
            )
        local = LocalSequence(visits, policy)
        result = local.route(tokens, loss, return_trace)
        if return_trace:
            assert local.producers is not None
            self.exit_coordinates = local.producers.coordinates
            self.exit_rounds = local.producers.rounds
        return result

    def __validate_decoder(self, state: TransformerDecoderLayerState) -> None:
        neuron = self.owner.neuron_config
        assert neuron.axons_config is not None
        if (
            self.owner.sequence_routing_mode
            is not NeuronSequenceRoutingOptions.SEQUENTIAL
            or neuron.sequence_compression_config is not None
            or neuron.sequence_residual_config is not None
            or neuron.axons_config.memory_config is not None
        ):
            raise ValueError(
                "Decoder cluster routing requires fixed sequential visits with "
                "whole-sequence compression, residuals and axon memory disabled."
            )
        SequenceTokens.validate_masks(
            state.hidden, state.target_key_padding_mask, state.target_attention_mask
        )

    def __sequential(
        self,
        state: SequenceState,
        return_trace: bool,
        context: NeuronClusterForwardContext,
    ) -> tuple[SequenceState, list[NeuronClusterTraceStep]]:
        from emperor.transformer import TransformerEncoderLayerState

        history: list[SequenceTokens] = []
        if self.owner.neuron_config.sequence_residual_config is not None and isinstance(
            state, TransformerEncoderLayerState
        ):
            history.append(
                SequenceTokens.from_state(
                    state, preserve_positions=self.owner.sequence_preserve_positions
                )
            )

        steps: list[NeuronClusterTraceStep] = []
        names = sorted(self.owner.cluster, key=self.topology.parse_neuron_name)
        for name in names:
            context.called_neuron_names.add(name)
            neuron = self.owner.cluster[name]
            state = neuron(state)
            if history and isinstance(state, TransformerEncoderLayerState):
                state = SequenceTokens.read_history(neuron, state, history)
                history.append(
                    SequenceTokens.from_state(
                        state, preserve_positions=self.owner.sequence_preserve_positions
                    )
                )
            if return_trace:
                steps.append(self.__sequential_step(name, name != names[-1], state))
        return state, steps

    def __sequential_step(
        self, name: str, continues: bool, state: SequenceState
    ) -> NeuronClusterTraceStep:
        batch = state.hidden.size(0)
        coords = self.topology.parse_neuron_name(name)
        coordinates = torch.tensor(coords, device=state.hidden.device).expand(
            batch, 1, 3
        )
        valid = torch.ones((batch, 1), device=state.hidden.device, dtype=torch.bool)
        return NeuronClusterTraceStep.capture(
            state.hidden.new_ones((batch, 1)),
            coordinates,
            valid,
            ~valid,
            valid.new_zeros(batch, dtype=torch.long),
            ~valid[:, 0],
            valid[:, 0] & continues,
        )

    def trace(
        self, input_shape: tuple[int, ...], steps: list[NeuronClusterTraceStep]
    ) -> NeuronClusterTrace:
        entry, *following = steps
        entry_coordinates = self.owner.entry_coordinates
        if self.owner.sequence_routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
            entry_coordinates = entry_coordinates[:1]
        return NeuronClusterTrace(
            tuple(input_shape),
            entry_coordinates.detach().clone(),
            entry.probabilities,
            entry.selected_coordinates,
            entry.valid_mask,
            entry.escape_mask,
            entry.chosen_branch_indices,
            entry.halt_mask,
            entry.active_mask,
            following,
            self.exit_coordinates,
            self.exit_rounds,
            entry_gate_scored_mask=entry.gate_scored_mask,
            entry_threshold_halt_mask=entry.threshold_halt_mask,
            entry_forced_halt_mask=entry.forced_halt_mask,
        )
