from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn.functional import one_hot

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.validation.evolving_graph import (
    EvolvingGraphValidator,
)
from emperor.layers._composition.recurrent.variants.evolving_graph.config import (
    EvolvingGraphRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.evolving_graph.referral import (
    EdgeAugmentedAttention,
    EdgeReferral,
)
from emperor.layers._composition.recurrent.variants.evolving_graph.state import (
    EvolvingGraphLayerState,
    EvolvingGraphOutput,
    EvolvingGraphState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._state import MaskedSequenceLayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.standard import (
        StandardRecurrentState,
    )
    from emperor.layers._state import LayerState


class EvolvingGraphStep(ReasoningStep):
    VALIDATOR = EvolvingGraphValidator

    def __init__(self, cfg: EvolvingGraphRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.requires_sequence_input = True
        self.initial_edges = nn.Parameter(
            torch.randn(cfg.edge_slots, cfg.edge_dim) * cfg.edge_dim**-0.5
        )
        self.referral = EdgeReferral(cfg, width)
        self.message = EdgeAugmentedAttention(cfg, width)

    def _local_addresses(self, allowed: Tensor, precision: torch.dtype) -> Tensor:
        # Seed self, left and right when available. Further or missing slots
        # start with equal mass on legal destinations for this source.
        batch, count, _ = allowed.shape
        slot = torch.arange(self.initial_edges.size(0), device=allowed.device)
        offset = (slot == 2).long() - (slot == 1).long()
        neighbor = torch.arange(count, device=allowed.device)[:, None] + offset
        exists = (neighbor >= 0) & (neighbor < count) & (slot < 3)
        index = neighbor.clamp(0, count - 1).expand(batch, -1, -1)
        selected = allowed.gather(2, index) & exists
        uniform = allowed.to(precision) / allowed.sum(-1, keepdim=True).clamp_min(1)
        return torch.where(
            selected.unsqueeze(-1),
            one_hot(index, count).to(precision),
            uniform.unsqueeze(2),
        )

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> EvolvingGraphState:
        config = cast(EvolvingGraphRecurrentConfig, self.cfg)
        validator = cast(type[EvolvingGraphValidator], self.VALIDATOR)
        hidden = state.hidden
        nodes = hidden.movedim(self._batch_axis(hidden), 0)
        validator.validate_budget(config, nodes)
        layout = RecurrentSequenceLayout(replace(state, hidden=nodes))
        padding = layout.token_padding_mask()
        validator.validate_layout(nodes, padding, layout.requires_prefixes(False))
        active = (
            torch.ones(nodes.shape[:2], dtype=torch.bool, device=nodes.device)
            if padding is None
            else ~padding
        )
        allowed = active.unsqueeze(1) & active.unsqueeze(2)
        addresses = edges = None
        context = state
        if isinstance(state, EvolvingGraphLayerState):
            if state.allowed_destinations is not None:
                validator.validate_allowed(state.allowed_destinations, nodes)
                allowed = allowed & state.allowed_destinations
            validator.validate_topology(config, state, active, allowed)
            addresses = state.initial_addresses
            edges = state.initial_edge_features
            # The processor needs the node context. Keep graph inputs and
            # diagnostics out of its mutable state and off the next trajectory.
            context = replace(
                state,
                initial_addresses=None,
                initial_edge_features=None,
                allowed_destinations=None,
                addresses=None,
                edge_features=None,
            )
        precision = torch.promote_types(hidden.dtype, torch.float32)
        if addresses is None:
            addresses = self._local_addresses(allowed, precision)
        if edges is None:
            edges = self.initial_edges.expand(*nodes.shape[:2], -1, -1)
        return EvolvingGraphState(
            fixed_input=hidden,
            context_state=context,
            transition_index=0,
            hidden=hidden,
            loss=state.loss if include_caller_loss else None,
            addresses=addresses.to(precision),
            edge_features=edges.to(hidden.dtype).masked_fill(
                ~active[:, :, None, None], 0
            ),
            allowed=allowed,
            active=active,
            residual_state=self.pipeline.new_recurrent_residual_state(hidden),
        )

    def _run_block(
        self, state: LayerState, *, complete_prefix: bool = False
    ) -> LayerState:
        if not isinstance(state, EvolvingGraphLayerState) or (
            state.key_padding_mask is None and state.attention_mask is None
        ):
            return super()._run_block(state, complete_prefix=complete_prefix)
        # Sequence processors consume masks through the sequence input contract.
        context = MaskedSequenceLayerState(
            state.hidden,
            loss=state.loss,
            key_padding_mask=state.key_padding_mask,
            attention_mask=state.attention_mask,
            residual_state=state.residual_state,
        )
        output = super()._run_block(context, complete_prefix=complete_prefix)
        return replace(state, hidden=output.hidden, loss=output.loss)

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> EvolvingGraphOutput:
        current = cast(EvolvingGraphState, recurrent_state)
        axis = self._batch_axis(current.hidden)
        active = current.active.unsqueeze(-1)
        nodes = current.hidden.movedim(axis, 0).masked_fill(~active, 0)
        edges, addresses = self.referral(
            nodes, current.edge_features, current.addresses, current.allowed
        )
        messages, addresses = self.message(nodes, edges, addresses, current.allowed)
        inputs = messages.masked_fill(~active, 0).movedim(0, axis)
        output = self.pipeline.process_recurrent_transition(
            current.layer_state_for_transition(inputs),
            run_model=self._run_block,
            recurrent_state=current,
            target_state=target_state,
        )
        validator = cast(type[EvolvingGraphValidator], self.VALIDATOR)
        validator.validate_transition(inputs, output.hidden, addresses, edges)
        hidden = torch.where(active.movedim(0, axis), output.hidden, current.hidden)
        return EvolvingGraphOutput(
            hidden=hidden,
            loss=output.loss,
            context=output,
            addresses=addresses,
            edge_features=edges,
        )

    def update_state(
        self,
        recurrent_state: StandardRecurrentState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> EvolvingGraphState:
        output = cast(EvolvingGraphOutput, output_state)
        public = replace(output.context, hidden=output.hidden, loss=output.loss)
        updated = super().update_state(
            recurrent_state, public, tracks_gradients, observe_transition
        )
        return replace(
            cast(EvolvingGraphState, updated),
            addresses=output.addresses,
            edge_features=output.edge_features,
        )

    def finalize(self, recurrent_state: StandardRecurrentState) -> LayerState:
        result = super().finalize(recurrent_state)
        if isinstance(result, EvolvingGraphLayerState):
            current = cast(EvolvingGraphState, recurrent_state)
            return replace(
                result, addresses=current.addresses, edge_features=current.edge_features
            )
        return result
