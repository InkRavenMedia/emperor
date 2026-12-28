from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import ClassVar, cast

import torch
from torch import Tensor
from torch.nn.functional import one_hot

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.flow_reasoning import (
    FlowReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.flow_reasoning.config import (
    FlowReasoningRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.flow_reasoning.state import (
    FlowReasoningLayerState,
    FlowReasoningState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState, MaskedSequenceLayerState

_Decoder = Callable[[Tensor], Tensor]


class FlowReasoningStep(ReasoningStep):
    """Advance the transport clock once after revising a clean categorical belief."""

    VALIDATOR = FlowReasoningValidator
    _decoders: ClassVar[ContextVar[dict[FlowReasoningStep, _Decoder]]] = ContextVar(
        "flow_solution_decoders"
    )

    def __init__(self, cfg: FlowReasoningRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        classes = cast(int, cfg.solution_classes)
        self.solution_classes = classes
        self.belief_updates_per_interval = cfg.belief_updates_per_interval
        self.max_solution_elements = cfg.max_solution_elements
        self.max_denoiser_calls = cfg.max_denoiser_calls
        self.field_projection = RecurrentProjection(
            cfg.field_projection_config, classes, width
        )
        self.belief_projection = RecurrentProjection(
            cfg.belief_projection_config, classes, width
        )
        self.time_projection = RecurrentProjection(cfg.time_projection_config, 1, width)
        self.solution_head = (
            None
            if cfg.use_package_decoder_flag
            else RecurrentProjection(cfg.solution_head_config, width, classes)
        )

    @contextmanager
    def bind_solution_decoder(self, decoder: _Decoder) -> Generator[None]:
        """Borrow an existing package head without registering its parameters twice."""
        validator = cast(type[FlowReasoningValidator], self.VALIDATOR)
        validator.validate_decoder_binding(self.solution_head is None, decoder)
        token = self._decoders.set({**self._decoders.get({}), self: decoder})
        try:
            yield
        finally:
            self._decoders.reset(token)

    def _decoder(self) -> _Decoder:
        if self.solution_head is not None:
            return self.solution_head
        decoder = self._decoders.get({}).get(self)
        validator = cast(type[FlowReasoningValidator], self.VALIDATOR)
        validator.validate_decoder_binding(True, decoder)
        return cast(_Decoder, decoder)

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> FlowReasoningState:
        hidden = state.hidden
        axis = self._batch_axis(hidden)
        layout = RecurrentSequenceLayout(replace(state, hidden=hidden.movedim(axis, 0)))
        validator = cast(type[FlowReasoningValidator], self.VALIDATOR)
        validator.validate_problem(
            state,
            self.solution_classes,
            self.max_solution_elements,
            layout.requires_prefixes(False),
        )
        self._decoder()
        padding = layout.token_padding_mask()
        if padding is not None:
            padding = padding.movedim(0, axis)
        precision = torch.promote_types(hidden.dtype, torch.float32)
        noise = known = values = None
        context = state
        if isinstance(state, FlowReasoningLayerState):
            noise = state.initial_noise
            known = state.known_mask
            if known is not None and state.known_ids is not None:
                ids = state.known_ids.masked_fill(~known, 0)
                values = one_hot(ids, self.solution_classes).to(precision)
            # Never pass withheld IDs or stale answer diagnostics to a custom block.
            context = replace(
                state,
                initial_noise=None,
                known_ids=None,
                known_mask=None,
                solution_probabilities=None,
                solution_field=None,
            )
        validator.validate_padding(hidden, padding, known)
        if noise is None:
            noise = torch.randn(
                *hidden.shape[:-1],
                self.solution_classes,
                device=hidden.device,
                dtype=precision,
            )
        field = noise.to(precision)
        initial = FlowReasoningState(
            fixed_input=hidden,
            hidden=hidden,
            context_state=context,
            loss=state.loss if include_caller_loss else None,
            transition_index=0,
            residual_state=self.pipeline.new_recurrent_residual_state(hidden),
            solution_field=field,
            solution_probabilities=torch.zeros_like(field),
            batch_axis=axis,
            padding=padding,
            known_mask=known,
            known_values=values,
        )
        return replace(
            initial,
            solution_field=initial.clamp(field),
            solution_probabilities=initial.clamp(initial.solution_probabilities),
        )

    def _run_block(
        self, state: LayerState, *, complete_prefix: bool = False
    ) -> LayerState:
        if (
            not isinstance(state, FlowReasoningLayerState)
            or state.key_padding_mask is None
        ):
            return super()._run_block(state, complete_prefix=complete_prefix)
        # Encoder blocks recognize padding through the sequence input contract.
        context = MaskedSequenceLayerState(
            state.hidden,
            loss=state.loss,
            key_padding_mask=state.key_padding_mask,
            residual_state=state.residual_state,
        )
        output = super()._run_block(context, complete_prefix=complete_prefix)
        return replace(state, hidden=output.hidden, loss=output.loss)

    def evaluate_belief(
        self, current: FlowReasoningState, time: float | Tensor
    ) -> tuple[FlowReasoningState, Tensor]:
        """One denoiser call shared by transport and supervised forcing."""
        problem = current.fixed_input
        clock = torch.as_tensor(time, dtype=problem.dtype, device=problem.device)
        model_input = (
            problem
            + self.field_projection(current.solution_field.to(problem.dtype))
            + self.belief_projection(current.solution_probabilities.to(problem.dtype))
            + self.time_projection(clock.expand(*problem.shape[:-1], 1))
        )
        if current.padding is not None:
            model_input = model_input.masked_fill(current.padding.unsqueeze(-1), 0)
        output = self.pipeline.process_recurrent_transition(
            current.layer_state_for_transition(model_input),
            run_model=self._run_block,
            recurrent_state=current,
            previous_hidden=model_input,
        )
        logits = self._decoder()(output.hidden)
        validator = cast(type[FlowReasoningValidator], self.VALIDATOR)
        validator.validate_output(problem, output.hidden, logits, self.solution_classes)
        if current.padding is not None:
            output = replace(
                output,
                hidden=torch.where(
                    current.padding.unsqueeze(-1), problem, output.hidden
                ),
            )
        probabilities = logits.to(current.solution_field.dtype).softmax(-1)
        return replace(
            current,
            hidden=output.hidden,
            loss=output.loss,
            context_state=output,
            solution_probabilities=current.clamp(probabilities),
        ), logits

    def forward(
        self,
        recurrent_state: StandardRecurrentState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> FlowReasoningState:
        recurrent_state = cast(FlowReasoningState, recurrent_state)
        horizon = cast(int, recurrent_state.transition_limit)
        time = recurrent_state.transition_index / horizon
        current = recurrent_state
        with self._observe_model(observe_transition):
            for _ in range(self.belief_updates_per_interval):
                current, _ = self.evaluate_belief(current, time)
        # Uniform Euler has dt/(1-t) = 1/(M-i). The final endpoint is exact.
        remaining = horizon - recurrent_state.transition_index
        field = current.solution_probabilities
        if remaining > 1:
            field = torch.lerp(current.solution_field, field, 1 / remaining)
        updated = super().update_state(
            recurrent_state, current.context_state, tracks_gradients, observe_transition
        )
        return replace(
            cast(FlowReasoningState, updated),
            solution_field=current.clamp(field),
            solution_probabilities=current.solution_probabilities,
        )

    def finalize(self, recurrent_state: StandardRecurrentState) -> LayerState:
        recurrent_state = cast(FlowReasoningState, recurrent_state)
        result = super().finalize(recurrent_state)
        if isinstance(result, FlowReasoningLayerState):
            result.solution_field = recurrent_state.solution_field
            result.solution_probabilities = recurrent_state.solution_probabilities
        return result
