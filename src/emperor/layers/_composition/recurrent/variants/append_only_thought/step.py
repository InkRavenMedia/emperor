from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import ClassVar, cast

import torch
from torch import Tensor, nn

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.validation.append_only_thought import (
    AppendOnlyThoughtValidator,
)
from emperor.layers._composition.recurrent.variants.append_only_thought.config import (
    AppendOnlyThoughtRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.append_only_thought.prefix import (
    ThoughtPrefix,
)
from emperor.layers._composition.recurrent.variants.append_only_thought.state import (
    AppendOnlyThoughtLayerState,
    AppendOnlyThoughtState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._composition.recurrent.variants.standard import (
    StandardRecurrentState,
)
from emperor.layers._state import CausalPrefixLayerState, LayerState

_Embedding = Callable[[Tensor, Tensor], Tensor]
_Normalizer = Callable[[Tensor], Tensor]
_Binding = tuple[_Embedding, _Normalizer | None]


class AppendOnlyThoughtStep(ReasoningStep):
    """Feed each valid endpoint back once, keeping the previous inputs immutable."""

    VALIDATOR = AppendOnlyThoughtValidator
    _bindings: ClassVar[ContextVar[dict[AppendOnlyThoughtStep, _Binding]]] = ContextVar(
        "thought_position_embeddings"
    )

    def __init__(self, cfg: AppendOnlyThoughtRecurrentConfig) -> None:
        super().__init__(cfg)
        self.requires_sequence_input = True
        self.use_package_embedding = bool(cfg.use_package_embedding_flag)
        self.pause = cfg.constant_pause_flag
        self.native = cfg.native_sequence_block()
        self.mix = (
            not self.native
            if cfg.pointwise_mixing_flag is None
            else cfg.pointwise_mixing_flag
        )
        width = cast(int, cfg.output_dim)
        spread = cfg.initialization_standard_deviation
        self.begin_marker = nn.Parameter(
            AppendOnlyThoughtState.new_initial_buffer(width, spread)
        )
        self.end_marker = nn.Parameter(
            AppendOnlyThoughtState.new_initial_buffer(width, spread)
        )

    @contextmanager
    def bind_embedding(
        self, embed: _Embedding, normalize_feedback: _Normalizer | None = None
    ) -> Generator[None]:
        """Borrow the caller's position and normalization rules for one decoder call."""
        validator = cast(type[AppendOnlyThoughtValidator], self.VALIDATOR)
        validator.validate_binding(
            self.use_package_embedding, embed, normalize_feedback
        )
        token = self._bindings.set(
            {**self._bindings.get({}), self: (embed, normalize_feedback)}
        )
        try:
            yield
        finally:
            self._bindings.reset(token)

    def _encode(self, values: Tensor, positions: Tensor) -> Tensor:
        if not self.use_package_embedding:
            return values
        validator = cast(type[AppendOnlyThoughtValidator], self.VALIDATOR)
        binding = self._bindings.get({}).get(self)
        if binding is None:
            validator.validate_binding(True, None, None)
        embed, _ = cast(_Binding, binding)
        encoded = embed(values, positions)
        validator.validate_embedding(values, encoded)
        return encoded.to(values.dtype)

    def _feedback(self, raw: Tensor) -> Tensor:
        if self.pause:
            return torch.zeros_like(raw)
        binding = self._bindings.get({}).get(self)
        if binding is None or binding[1] is None:
            return raw
        normalized = binding[1](raw)
        cast(type[AppendOnlyThoughtValidator], self.VALIDATOR).validate_embedding(
            raw, normalized
        )
        return normalized

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> AppendOnlyThoughtState:
        first = state.hidden.movedim(self._batch_axis(state.hidden), 0)
        validator = cast(type[AppendOnlyThoughtValidator], self.VALIDATOR)
        validator.validate_capacity(
            cast(AppendOnlyThoughtRecurrentConfig, self.cfg),
            first.size(0),
            first.size(1),
            first.size(2),
        )
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        layout.requires_prefixes(True)
        padding = layout.token_padding_mask()
        if padding is None:
            padding = torch.zeros(
                first.shape[:2], dtype=torch.bool, device=first.device
            )
        validator.validate_padding(first, padding)
        positions = (~padding).cumsum(1)
        begin = self._encode(self.begin_marker.to(first).expand_as(first), positions)
        context = (
            replace(state, thoughts=None)
            if isinstance(state, AppendOnlyThoughtLayerState)
            else state
        )
        return AppendOnlyThoughtState(
            fixed_input=state.hidden,
            hidden=state.hidden,
            context_state=context,
            loss=state.loss if include_caller_loss else None,
            transition_index=0,
            padding=padding,
            positions=positions,
            begin=begin,
        )

    def _process_prefix(self, state: LayerState) -> LayerState:
        if self.native:
            return self._run_block(state)
        axis = self._batch_axis(state.hidden)
        hidden = state.hidden.movedim(axis, 0)
        padding = cast(CausalPrefixLayerState, state).target_key_padding_mask
        rows = hidden[~padding]
        # A pointwise affine under autocast produces the active low precision.
        # Bind the same dtype at both sides of the recurrent block contract.
        device_type = rows.device.type
        if rows.dtype == torch.float32 and torch.is_autocast_enabled(device_type):
            rows = rows.to(torch.get_autocast_dtype(device_type))
        output = self._run_block(LayerState(rows))
        values = torch.zeros_like(hidden)
        values[~padding] = output.hidden.to(hidden.dtype)
        return replace(state, hidden=values.movedim(0, axis), loss=output.loss)

    def _endpoints(
        self, state: AppendOnlyThoughtState, additions: tuple[Tensor, ...]
    ) -> tuple[Tensor, Tensor | None]:
        axis = self._batch_axis(state.fixed_input)
        prompt = state.fixed_input.movedim(axis, 0)
        endpoints: list[Tensor] = []
        cost = None
        for index in range(prompt.size(1)):
            prefix = ThoughtPrefix.create(prompt, state.padding, additions, index, axis)
            inputs = prefix.inputs(self.mix)
            local = replace(state, context_state=inputs, hidden=inputs.hidden)
            output = self.pipeline.process_recurrent_transition(
                inputs, run_model=self._process_prefix, recurrent_state=local
            )
            endpoints.append(prefix.endpoint(output.hidden))
            if output.loss is not None:
                cost = LayerState.sum_losses(
                    cost, LayerState.reduce_auxiliary_loss(output.loss)
                )
        values = torch.stack(endpoints, dim=1).masked_fill(
            state.padding.unsqueeze(-1), 0
        )
        return values, cost

    def forward(
        self,
        recurrent_state: StandardRecurrentState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> AppendOnlyThoughtState:
        state = cast(AppendOnlyThoughtState, recurrent_state)
        index = state.transition_index + 1
        terminal = index == state.transition_limit
        with self._observe_model(observe_transition):
            raw, cost = self._endpoints(state, (state.begin, *state.embeddings))
            feedback = self._feedback(raw).masked_fill(state.padding.unsqueeze(-1), 0)
            token = self._encode(feedback, state.positions + index)
            embeddings = (*state.embeddings, token)
            visible = feedback
            if terminal:
                end = self._encode(
                    self.end_marker.to(raw).expand_as(raw), state.positions + index + 1
                )
                visible, final_cost = self._endpoints(
                    state, (state.begin, *embeddings, end)
                )
                cost = LayerState.sum_losses(cost, final_cost)
        public = replace(
            state.context_state,
            hidden=visible.movedim(0, self._batch_axis(state.hidden)),
            loss=LayerState.sum_losses(state.loss, cost),
            halting_state=None,
        )
        updated = super().update_state(
            state, public, tracks_gradients, observe_transition
        )
        return replace(
            cast(AppendOnlyThoughtState, updated),
            embeddings=embeddings,
            thoughts=(*state.thoughts, feedback),
        )

    def finalize(self, recurrent_state: StandardRecurrentState) -> LayerState:
        result = super().finalize(recurrent_state)
        if isinstance(result, AppendOnlyThoughtLayerState):
            state = cast(AppendOnlyThoughtState, recurrent_state)
            result.thoughts = torch.stack(state.thoughts, dim=2)
        return result
