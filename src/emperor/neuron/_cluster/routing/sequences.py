"""Cluster traversal whose unit of execution is a whole sequence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.neuron._cluster.routing.beam import (
    _BeamSelection,
    select_next_beams,
    top_beam_slots,
)
from emperor.neuron._cluster.routing.sequence_halting import SequenceHalting
from emperor.neuron._cluster.routing.sequence_tokens import (
    SequenceTokens,
    read_sequence_history,
)
from emperor.neuron._cluster.routing.state import (
    NeuronClusterRouteState,
    _NeuronClusterForwardContext,
)
from emperor.neuron._options import NeuronSequenceRoutingOptions
from emperor.neuron._trace import NeuronClusterTrace, NeuronClusterTraceStep
from emperor.transformer import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.routing.delegate import ClusterRoutingDelegate
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate


@dataclass
class _Branch:
    rows: Tensor
    slots: Tensor
    tokens: SequenceTokens


@dataclass
class _SequenceBeams:
    tokens: SequenceTokens
    raw: SequenceTokens
    coordinates: Tensor
    probabilities: Tensor
    active: Tensor
    escaped: Tensor


class SequenceRouting:
    def __init__(
        self,
        owner: NeuronCluster,
        routing: ClusterRoutingDelegate,
        topology: ClusterTopologyDelegate,
    ):
        self.owner = owner
        self.routing = routing
        self.topology = topology
        self.history_enabled = (
            owner.cfg.neuron_config.sequence_residual_config is not None
        )
        self.preserve_positions = bool(owner.cfg.sequence_preserve_positions)

    def run(
        self,
        state: TransformerEncoderLayerState | TransformerDecoderLayerState,
        return_trace: bool,
        context: _NeuronClusterForwardContext,
    ) -> tuple[
        TransformerEncoderLayerState | TransformerDecoderLayerState,
        list[NeuronClusterTraceStep],
    ]:
        if state.hidden.ndim != 3 or state.hidden.shape[-1] != self.owner.input_dim:
            raise ValueError(
                "Sequence routing requires [batch, tokens, cluster input_dim]."
            )
        sequential = (
            self.owner.cfg.sequence_routing_mode
            is NeuronSequenceRoutingOptions.SEQUENTIAL
        )
        if isinstance(state, TransformerDecoderLayerState):
            neuron = self.owner.cfg.neuron_config
            if (
                not sequential
                or neuron.sequence_compression_config is not None
                or neuron.sequence_residual_config is not None
                or neuron.axons_config.memory_config is not None
            ):
                raise ValueError(
                    "Decoder cluster routing requires fixed sequential visits with "
                    "whole-sequence compression, residuals and axon memory disabled."
                )
        elif not sequential:
            if self.owner.beam_width > 1:
                return self._learned_beams(state, context), []
            return self._learned(state, return_trace, context)
        return self._sequential(state, return_trace, context)

    def _sequential(
        self,
        state: TransformerEncoderLayerState | TransformerDecoderLayerState,
        return_trace: bool,
        context: _NeuronClusterForwardContext,
    ) -> tuple[
        TransformerEncoderLayerState | TransformerDecoderLayerState,
        list[NeuronClusterTraceStep],
    ]:
        history = []
        if self.history_enabled and isinstance(state, TransformerEncoderLayerState):
            history.append(
                SequenceTokens.from_state(
                    state, preserve_positions=self.preserve_positions
                )
            )
        steps = []
        names = sorted(self.owner.cluster, key=self.topology.parse_neuron_name)
        for name in names:
            context.called_neuron_names.add(name)
            neuron = self.owner.cluster[name]
            state = neuron(state)
            if self.history_enabled and isinstance(state, TransformerEncoderLayerState):
                state = read_sequence_history(neuron, state, history)
                history.append(
                    SequenceTokens.from_state(
                        state, preserve_positions=self.preserve_positions
                    )
                )
            if return_trace:
                coords = self.topology.parse_neuron_name(name)
                batch = state.hidden.size(0)
                coordinates = torch.tensor(coords, device=state.hidden.device).expand(
                    batch, 1, 3
                )
                valid = torch.ones(
                    (batch, 1), device=state.hidden.device, dtype=torch.bool
                )
                steps.append(
                    self._step(
                        state.hidden.new_ones((batch, 1)),
                        coordinates,
                        valid,
                        ~valid,
                        ~valid[:, 0],
                        valid[:, 0] & (name != names[-1]),
                    )
                )
        return state, steps

    def _learned(
        self,
        state: TransformerEncoderLayerState,
        return_trace: bool,
        context: _NeuronClusterForwardContext,
    ) -> tuple[TransformerEncoderLayerState, list[NeuronClusterTraceStep]]:
        tokens = SequenceTokens.from_state(
            state, preserve_positions=self.preserve_positions
        )
        history = [tokens] if self.history_enabled else []
        probabilities, coords, loss = self.routing.route_entry_input(
            tokens.summary(), observe_routes=context.observe_routes
        )
        if state.loss is not None:
            loss = loss + state.loss
        active = torch.ones(
            tokens.hidden.size(0), device=tokens.hidden.device, dtype=torch.bool
        )
        escaped = torch.zeros_like(active)
        halting = SequenceHalting(self.owner.halting_model)
        steps = []
        for hop in range(self.owner.max_steps + 1):
            raw, valid, escapes, branch_loss = self._visit(
                tokens, probabilities, coords, active, history, context
            )
            if branch_loss is not None:
                loss = loss + branch_loss
            winner = probabilities.argmax(dim=1)
            rows = torch.arange(winner.size(0), device=winner.device)
            winning_valid = valid[rows, winner]
            escaped = escaped | (active & ~winning_valid)
            tokens = halting.update(raw, valid.any(dim=1))
            # A winning escape leaves with the actual mixed output of that round.
            tokens = replace(
                raw,
                hidden=torch.where(escaped[:, None, None], raw.hidden, tokens.hidden),
            )
            halted = halting.halt_mask(tokens)
            active = active & winning_valid & ~halted
            if self.history_enabled:
                history.append(raw)
            if return_trace:
                steps.append(
                    self._step(probabilities, coords, valid, escapes, halted, active)
                )
            if hop == self.owner.max_steps or not active.any():
                break
            route_state = NeuronClusterRouteState(
                hidden=tokens.summary(),
                positions=coords[rows, winner],
                active_mask=active,
                escaped_mask=escaped,
                final_mask=~active,
                halting_state=None,
                loss=loss,
            )
            routes = self.routing.collect_routes(
                route_state, active, observe_routes=context.observe_routes
            )
            probabilities, coords, loss = (
                routes.probabilities,
                routes.coordinates,
                routes.loss,
            )

        tokens, ponder = halting.finish(tokens, raw, escaped)
        if ponder is not None:
            loss = loss + ponder
        return replace(tokens.state(), loss=context.add_routing_loss(loss)), steps

    def _learned_beams(
        self,
        state: TransformerEncoderLayerState,
        context: _NeuronClusterForwardContext,
    ) -> TransformerEncoderLayerState:
        batch_size = state.hidden.size(0)
        if batch_size == 0:
            return state
        width = self.owner.beam_width
        tokens = SequenceTokens.from_state(
            state, preserve_positions=self.preserve_positions
        )
        probabilities, coords, loss = self.routing.route_entry_input(
            tokens.summary(), observe_routes=context.observe_routes
        )
        if state.loss is not None:
            loss = loss + state.loss
        active = torch.ones(batch_size, device=tokens.hidden.device, dtype=torch.bool)
        beams = _SequenceBeams(
            tokens,
            tokens,
            coords.new_zeros((batch_size, 3)),
            probabilities.new_ones(batch_size),
            active,
            torch.zeros_like(active),
        )
        history = [tokens] if self.history_enabled else []
        halting = SequenceHalting(self.owner.halting_model)

        for hop in range(self.owner.max_steps + 1):
            branches, valid, _, branch_loss = self._process_branches(
                beams.tokens, coords, active, history, context
            )
            if branch_loss is not None:
                loss = loss + branch_loss
            if hop == 0:
                slots, indices = top_beam_slots(probabilities, width)
                usable = slots.reshape(-1) > 0
                selection = _BeamSelection(
                    torch.arange(batch_size, device=coords.device).repeat_interleave(
                        width
                    ),
                    indices.reshape(-1),
                    usable,
                    usable,
                    slots.reshape(-1),
                )
            else:
                selection = select_next_beams(
                    beams.probabilities, probabilities, active, batch_size, width
                )
            parents = selection.parent_rows
            retained = selection.usable_mask
            expanded = selection.expansion_mask
            selected_valid = expanded & valid[parents, selection.branch_indices]
            raw = self._gather_beam_tokens(
                beams, branches, selection, probabilities.size(1)
            )
            halting.gather_rows(parents, retained)
            tokens = halting.update(raw, selected_valid)
            escaped = retained & torch.where(
                expanded, ~selected_valid, beams.escaped[parents]
            )
            active = selected_valid & ~halting.halt_mask(tokens)
            coordinates = torch.where(
                expanded.unsqueeze(1),
                coords[parents, selection.branch_indices],
                beams.coordinates[parents],
            )
            beams = _SequenceBeams(
                tokens, raw, coordinates, selection.path_probabilities, active, escaped
            )
            if self.history_enabled:
                history = [item.rows(parents) for item in history] + [raw]
            if hop == self.owner.max_steps or not active.any():
                break
            routes = self.routing.collect_routes(
                NeuronClusterRouteState(
                    hidden=tokens.summary(),
                    positions=coordinates,
                    active_mask=active,
                    escaped_mask=escaped,
                    final_mask=~active,
                    halting_state=None,
                    loss=loss,
                ),
                active,
                observe_routes=context.observe_routes,
            )
            loss = routes.loss
            if routes.probabilities is None or routes.coordinates is None:
                break
            probabilities, coords, active = (
                routes.probabilities,
                routes.coordinates,
                routes.called_mask,
            )
        tokens, ponder = halting.finish(
            beams.tokens, beams.raw, beams.escaped, beams.probabilities
        )
        if ponder is not None:
            loss = loss + ponder
        weights = beams.probabilities.reshape(batch_size, width)
        hidden = tokens.hidden.unflatten(0, (batch_size, width))
        weighted = hidden * weights[..., None, None]
        hidden = weighted.masked_fill((weights == 0)[..., None, None], 0).sum(dim=1)
        padding = tokens.padding.unflatten(0, (batch_size, width))
        padding = (padding | (weights == 0).unsqueeze(-1)).all(dim=1)
        first_slots = torch.arange(batch_size, device=hidden.device) * width
        merged = replace(tokens.rows(first_slots), hidden=hidden, padding=padding)
        return replace(merged.state(), loss=context.add_routing_loss(loss))

    @staticmethod
    def _gather_beam_tokens(
        beams: _SequenceBeams,
        branches: list[_Branch],
        selection: _BeamSelection,
        branch_count: int,
    ) -> SequenceTokens:
        parents = selection.parent_rows
        tokens = beams.tokens.rows(parents)
        raw = beams.raw.rows(parents)
        length = (
            max(
                tokens.hidden.size(1),
                *(branch.tokens.hidden.size(1) for branch in branches),
            )
            if branches
            else tokens.hidden.size(1)
        )
        tokens, raw = tokens.pad_to(length), raw.pad_to(length)
        expanded = selection.expansion_mask
        hidden = torch.where(expanded[:, None, None], tokens.hidden, raw.hidden)
        padding = torch.where(expanded[:, None], tokens.padding, raw.padding)
        selected_slots = expanded.nonzero(as_tuple=True)[0]
        branch_to_slot = parents.new_full(
            (beams.tokens.hidden.size(0) * branch_count,), -1
        )
        branch_to_slot[
            parents[selected_slots] * branch_count
            + selection.branch_indices[selected_slots]
        ] = selected_slots
        for branch in branches:
            destinations = branch_to_slot[branch.rows * branch_count + branch.slots]
            keep = destinations >= 0
            output = branch.tokens.pad_to(length)
            dtype = torch.promote_types(hidden.dtype, output.hidden.dtype)
            hidden = hidden.to(dtype).index_copy(
                0, destinations[keep], output.hidden[keep].to(dtype)
            )
            padding = padding.index_copy(0, destinations[keep], output.padding[keep])
        return replace(tokens, hidden=hidden, padding=padding)

    def _process_branches(
        self,
        tokens: SequenceTokens,
        coords: Tensor,
        active: Tensor,
        history: list[SequenceTokens],
        context: _NeuronClusterForwardContext,
    ) -> tuple[list[_Branch], Tensor, Tensor, Tensor | None]:
        groups, valid, escapes = self.routing.group_valid_process_calls(coords, active)
        branches = []
        loss = None
        for name, selections in groups.items():
            rows, slots = torch.tensor(selections, device=coords.device).unbind(dim=1)
            neuron = self.owner.cluster[name]
            incoming = tokens.rows(rows)
            with self.routing.routed_processing_context():
                result = neuron(incoming.state())
            if self.routing.local_maturity_enabled:
                result = replace(
                    result,
                    hidden=self.routing.blend_birth_parent_output(
                        neuron,
                        result.hidden,
                        lambda parent, source=incoming: parent(source.state()).hidden,
                    ),
                )
            elif self.owner.growth_warmup_steps is not None:
                result = replace(
                    result,
                    hidden=self.routing.blend_warming_up_neuron_output(
                        neuron,
                        incoming.pad_to(result.hidden.size(1)).hidden,
                        result.hidden,
                    ),
                )
            result = read_sequence_history(neuron, result, history, rows)
            branches.append(
                _Branch(
                    rows,
                    slots,
                    SequenceTokens.from_state(
                        result, preserve_positions=tokens.preserve_positions
                    ),
                )
            )
            if result.loss is not None:
                loss = result.loss if loss is None else loss + result.loss
            self.routing.record_routed_training_call(neuron)
            context.called_neuron_names.add(name)
        return branches, valid, escapes, loss

    def _visit(
        self,
        tokens: SequenceTokens,
        probabilities: Tensor,
        coords: Tensor,
        active: Tensor,
        history: list[SequenceTokens],
        context: _NeuronClusterForwardContext,
    ) -> tuple[SequenceTokens, Tensor, Tensor, Tensor | None]:
        branches, valid, escapes, loss = self._process_branches(
            tokens, coords, active, history, context
        )
        # Escaping branches relay their input; finished images keep their last result.
        width = max(
            [
                tokens.hidden.size(1),
                *(branch.tokens.hidden.size(1) for branch in branches),
            ]
        )
        source = tokens.pad_to(width)
        relay = (probabilities * escapes).sum(dim=1)
        relay = torch.where(active, relay, torch.ones_like(relay))
        hidden = source.hidden * relay[:, None, None]
        lengths = (~source.padding).sum(dim=1)
        for branch in branches:
            output = branch.tokens.pad_to(width)
            weighted = (
                output.hidden * probabilities[branch.rows, branch.slots, None, None]
            )
            dtype = torch.promote_types(hidden.dtype, weighted.dtype)
            hidden = hidden.to(dtype).index_add(0, branch.rows, weighted.to(dtype))
            lengths = lengths.scatter_reduce(
                0, branch.rows, (~output.padding).sum(dim=1), reduce="amax"
            )
        padding = (
            source.padding
            if source.preserve_positions
            else torch.arange(width, device=hidden.device) >= lengths[:, None]
        )
        return replace(source, hidden=hidden, padding=padding), valid, escapes, loss

    @staticmethod
    def _step(
        probabilities: Tensor,
        coords: Tensor,
        valid: Tensor,
        escapes: Tensor,
        halted: Tensor,
        active: Tensor,
    ) -> NeuronClusterTraceStep:
        return NeuronClusterTraceStep(
            probabilities.detach(),
            coords.detach(),
            valid.detach(),
            escapes.detach(),
            probabilities.argmax(dim=1).detach(),
            halted.detach(),
            active.detach(),
        )

    def trace(
        self, input_shape: tuple[int, ...], steps: list[NeuronClusterTraceStep]
    ) -> NeuronClusterTrace:
        entry, *following = steps
        entry_coordinates = self.owner.entry_coordinates
        if (
            self.owner.cfg.sequence_routing_mode
            is NeuronSequenceRoutingOptions.SEQUENTIAL
        ):
            entry_coordinates = entry_coordinates[:1]
        return NeuronClusterTrace(
            tuple(input_shape),
            entry_coordinates.detach(),
            entry.probabilities,
            entry.selected_coordinates,
            entry.valid_mask,
            entry.escape_mask,
            entry.chosen_branch_indices,
            entry.halt_mask,
            entry.active_mask,
            following,
        )
