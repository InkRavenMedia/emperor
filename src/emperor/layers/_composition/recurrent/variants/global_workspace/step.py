from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import (
    ConfigurationVisit,
    DistributedForward,
    RecurrentSequenceLayout,
    RecurrentSlotLayout,
)
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.global_workspace import (
    GlobalWorkspaceValidator,
)
from emperor.layers._composition.recurrent.variants.global_workspace.state import (
    GlobalWorkspaceOutput,
    GlobalWorkspaceState,
)
from emperor.layers._composition.recurrent.variants.reasoning import (
    ReasoningStep,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from typing import Protocol

    from emperor.layers._composition.recurrent.variants.global_workspace.config import (
        GlobalWorkspaceRecurrentConfig,
    )
    from emperor.layers._composition.recurrent.variants.standard.state import (
        StandardRecurrentState,
    )

    class _AttentionCapacity(Protocol):
        batch_size: int
        target_sequence_length: int
        source_sequence_length: int


class GlobalWorkspaceStep(ReasoningStep):
    VALIDATOR = GlobalWorkspaceValidator

    def __init__(self, cfg: GlobalWorkspaceRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.scale = width**-0.5
        self.max_workspace_elements = cfg.max_workspace_elements
        self.top_k = cfg.top_k
        self.private_sequence = self.requires_sequence_input or any(
            hasattr(visit.config, "batch_first_flag")
            or hasattr(visit.config, "slots_per_expert")
            for visit in ConfigurationVisit.walk(cfg.block_config, "block_config")
        )
        self.attention_limits = self.__reserve_private_attention()
        # Sequence callers must retain the specialist axis until after broadcast.
        self.requires_sequence_input = True
        self.initial_slots = nn.Parameter(
            torch.randn(cfg.workspace_slots, width) * self.scale
        )
        self.write_query_model = RecurrentProjection(cfg.write_config, width, width)
        self.write_key_model = RecurrentProjection(cfg.write_config, width, width)
        self.write_value_model = RecurrentProjection(cfg.write_config, width, width)
        self.read_query_model = RecurrentProjection(cfg.read_config, width, width)
        self.read_key_model = RecurrentProjection(cfg.read_config, width, width)
        self.read_value_model = RecurrentProjection(cfg.read_config, width, width)
        self.gated_workspace = cfg.gated_workspace_flag
        if self.gated_workspace:
            gate = cfg.gate_projection_config
            self.gate_input_model = RecurrentProjection(gate, width, width)
            self.input_gate_model = RecurrentProjection(gate, width, width)
            self.forget_gate_model = RecurrentProjection(gate, width, width)
        validator = cast(type[GlobalWorkspaceValidator], self.VALIDATOR)
        validator.validate_private_modules(self)

    def __reserve_private_attention(self) -> tuple[tuple[int, int], ...]:
        # Convert B sequences of up to N sites into at most B*N singleton
        # sequences. Keep checking both original limits on the public input.
        limits: list[tuple[int, int]] = []
        for module in RecurrentSequenceLayout.layout_modules(self.block_model):
            expand = getattr(type(module), "expand_attention_batch_capacity", None)
            if callable(expand):
                attention = cast("_AttentionCapacity", module)
                length = min(
                    attention.target_sequence_length,
                    attention.source_sequence_length,
                )
                limits.append((attention.batch_size, length))
                expand(module, length)
        return tuple(limits)

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> GlobalWorkspaceState:
        hidden = state.hidden
        first = hidden.movedim(self._batch_axis(hidden), 0)
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        padding = layout.token_padding_mask()
        validator = cast(type[GlobalWorkspaceValidator], self.VALIDATOR)
        validator.validate_size(
            first.size(0),
            first.size(1) if first.ndim == 3 else 1,
            first.size(-1),
            self.initial_slots.size(0),
            self.max_workspace_elements,
        )
        validator.validate_visibility(layout.requires_prefixes(False), first, padding)
        validator.validate_attention_limits(first, self.attention_limits)
        if padding is not None:
            padding = padding.reshape(first.size(0), -1)
            DistributedForward.check_conditional(self.block_model)
        return GlobalWorkspaceState(
            fixed_input=hidden,
            hidden=hidden,
            context_state=state,
            slots=self.initial_slots.to(hidden).expand(first.size(0), -1, -1),
            padding=padding,
            loss=state.loss if include_caller_loss else None,
            transition_index=0,
            residual_state=self.pipeline.new_recurrent_residual_state(hidden),
        )

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> GlobalWorkspaceOutput:
        recurrent_state = cast(GlobalWorkspaceState, recurrent_state)
        hidden = recurrent_state.hidden
        axis = self._batch_axis(hidden)
        first = hidden.movedim(axis, 0)
        private = first.reshape(first.size(0), -1, first.size(-1))
        padding = recurrent_state.padding
        if padding is not None:
            private = private.masked_fill(padding.unsqueeze(-1), 0)
        slots = self.__write(private, recurrent_state.slots, padding)
        queries = self.read_query_model(private)
        keys = self.read_key_model(slots)
        weights = ((queries @ keys.transpose(1, 2)) * self.scale).softmax(-1)
        broadcast = weights @ self.read_value_model(slots)
        updated = private + broadcast
        if padding is not None:
            updated = updated.masked_fill(padding.unsqueeze(-1), 0)
        inputs = updated.reshape_as(first).movedim(0, axis)
        result = self.pipeline.process_recurrent_transition(
            recurrent_state.layer_state_for_transition(inputs),
            run_model=partial(self.__private_updates, padding=padding),
            recurrent_state=recurrent_state,
            target_state=target_state,
        )
        output = result.hidden
        if padding is not None:
            masked = padding.reshape(*first.shape[:-1], 1).movedim(0, axis)
            output = torch.where(masked, hidden, output)
        return GlobalWorkspaceOutput(hidden=output, loss=result.loss, slots=slots)

    def __write(self, private: Tensor, slots: Tensor, padding: Tensor | None) -> Tensor:
        queries = self.write_query_model(slots)
        keys = self.write_key_model(private)
        scores = (queries @ keys.transpose(1, 2)) * self.scale
        if padding is not None:
            scores = scores.masked_fill(padding.unsqueeze(1), -torch.inf)
            # A row without writers has no softmax distribution. Keep its old slots.
            scores = scores.masked_fill(padding.all(1)[:, None, None], 0)
        weights = scores.softmax(-1)
        if self.top_k is not None and self.top_k < weights.size(-1):
            winners = weights.topk(self.top_k, dim=-1)
            weights = torch.zeros_like(weights).scatter(
                -1, winners.indices, winners.values
            )
        candidate = weights @ self.write_value_model(private)
        if self.gated_workspace:
            projected = self.gate_input_model(private).relu()
            if padding is None:
                pooled = projected.mean(dim=1, keepdim=True)
            else:
                valid_count = (~padding).sum(dim=1).clamp_min(1)
                total = projected.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1)
                pooled = (total / valid_count.unsqueeze(-1)).unsqueeze(1)
            gate_input = pooled + slots.tanh()
            write = self.input_gate_model(gate_input).sigmoid()
            retain = self.forget_gate_model(gate_input).sigmoid()
            candidate = write * candidate.tanh() + retain * slots
        if padding is not None:
            candidate = torch.where(padding.all(1)[:, None, None], slots, candidate)
        return candidate

    def __private_updates(
        self, state: LayerState, *, padding: Tensor | None
    ) -> LayerState:
        axis = self._batch_axis(state.hidden)
        first = state.hidden.movedim(axis, 0)
        rows = first.reshape(-1, first.size(-1))
        active = None
        if padding is not None:
            active = (~padding).flatten().nonzero().flatten()
            if active.numel() == 0:
                return state
            rows = rows.index_select(0, active)
        # A sequence-aware processor may attend only to this specialist's row.
        private = rows.unsqueeze(1 - axis) if self.private_sequence else rows
        with RecurrentSlotLayout.bind(1, batch_first=axis == 0):
            result = self._run_block(LayerState(hidden=private, loss=state.loss))
        values = result.hidden.reshape_as(rows)
        if active is not None:
            values = (
                first.new_zeros(first.shape)
                .reshape(-1, first.size(-1))
                .index_copy(0, active, values)
            )
        return replace(
            state, hidden=values.reshape_as(first).movedim(0, axis), loss=result.loss
        )

    def update_state(
        self,
        recurrent_state: StandardRecurrentState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> GlobalWorkspaceState:
        output_state = cast(GlobalWorkspaceOutput, output_state)
        public = replace(
            recurrent_state.context_state,
            hidden=output_state.hidden,
            loss=output_state.loss,
            halting_state=None,
        )
        updated = super().update_state(
            recurrent_state, public, tracks_gradients, observe_transition
        )
        return replace(cast(GlobalWorkspaceState, updated), slots=output_state.slots)
