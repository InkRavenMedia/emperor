from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.predictive_correction import (
    PredictiveCorrectionValidator,
)
from emperor.layers._composition.recurrent.variants.predictive_correction.state import (
    CorrectionSweep,
    PredictiveCorrectionState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.predictive_correction.config import (
        PredictiveCorrectionRecurrentConfig,
    )
    from emperor.layers._composition.recurrent.variants.standard import (
        StandardRecurrentState,
    )


class PredictiveCorrectionStep(ReasoningStep):
    """Correct two representations by local errors and ordered feedforward drive."""

    VALIDATOR = PredictiveCorrectionValidator

    def __init__(self, cfg: PredictiveCorrectionRecurrentConfig) -> None:
        super().__init__(cfg)
        upper = (
            cfg.upper_block_config
            if cfg.upper_block_config is not None
            else cfg.block_config
        )
        self.upper_block_model = self._build_transition_model(
            upper, role="upper_block_config"
        )
        width = cast(int, cfg.output_dim)
        self.lower_predictor = RecurrentProjection(
            cfg.lower_predictor_config, width, width
        )
        self.upper_predictor = RecurrentProjection(
            cfg.upper_predictor_config, width, width
        )
        self._validator.validate_roles(
            self.block_model,
            self.upper_block_model,
            self.lower_predictor,
            self.upper_predictor,
        )
        self.lower_weight = cfg.lower_feedforward_weight
        self.upper_weight = cfg.upper_feedforward_weight
        self.feedback_weight = cfg.feedback_weight
        self.lower_step = cfg.lower_step_size
        self.upper_step = cfg.upper_step_size
        self.max_level_elements = cfg.max_level_elements

    @property
    def _validator(self) -> type[PredictiveCorrectionValidator]:
        return cast(type[PredictiveCorrectionValidator], self.VALIDATOR)

    def _run_upper(self, state: LayerState) -> LayerState:
        return self._call_transition_block(
            self.upper_block_model, state, role="upper_block_config"
        )

    @staticmethod
    def _valid(hidden: Tensor, padding: Tensor | None) -> Tensor:
        return hidden if padding is None else hidden.masked_fill(padding, 0)

    def _drive(
        self,
        state: PredictiveCorrectionState,
        value: Tensor,
        *,
        upper: bool,
        target_state: StandardRecurrentState | None = None,
    ) -> LayerState:
        # Keep the evidence and both prior representations out of reach of
        # processors that replace or mutate their input state.
        source = self._valid(value, state.padding)
        context = replace(
            state.context_state, hidden=source.clone(), loss=None, halting_state=None
        )
        output = self.pipeline.process_recurrent_transition(
            context,
            run_model=self._run_upper if upper else self._run_block,
            recurrent_state=state,
            previous_hidden=source,
            target_state=target_state,
        )
        hidden = self._valid(output.hidden, state.padding)
        self._validator.validate_level(hidden, value)
        return replace(output, hidden=hidden)

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> PredictiveCorrectionState:
        fixed = state.hidden
        axis = self._batch_axis(fixed)
        layout = RecurrentSequenceLayout(replace(state, hidden=fixed.movedim(axis, 0)))
        padding = layout.token_padding_mask()
        self._validator.validate_layout(
            fixed,
            padding,
            layout.requires_prefixes(hasattr(state, "target_attention_mask")),
            self.max_level_elements,
        )
        if padding is not None:
            padding = padding.movedim(0, axis).unsqueeze(-1)
        initial = PredictiveCorrectionState(
            fixed_input=fixed,
            context_state=state,
            transition_index=0,
            hidden=fixed,
            lower=fixed,
            padding=padding,
            loss=state.loss if include_caller_loss else None,
        )
        lower = self._drive(initial, fixed, upper=False)
        upper = self._drive(initial, lower.hidden, upper=True)
        return replace(
            initial,
            lower=lower.hidden,
            hidden=upper.hidden,
            context_state=upper,
            loss=LayerState.sum_losses(initial.loss, lower.loss, upper.loss),
        )

    def _error(
        self, prediction: Tensor, target: Tensor, padding: Tensor | None
    ) -> Tensor:
        precision = torch.promote_types(prediction.dtype, torch.float32)
        axis = self._batch_axis(target)
        if target.is_inference():
            target = target.clone()
        if padding is not None and padding.is_inference():
            padding = padding.clone()
        predicted = self._valid(prediction, padding).to(precision)
        goal = self._valid(target, padding).to(precision)
        squared = (predicted - goal).square().movedim(axis, 0).flatten(1)
        if padding is None:
            return squared.mean(1).sum()
        valid = (~padding).movedim(axis, 0).flatten(1).sum(1)
        count = valid.clamp_min(1) * target.size(-1)
        return (squared.sum(1) / count).sum()

    def _predict(
        self,
        decoder: RecurrentProjection,
        source: Tensor,
        target: Tensor,
        padding: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        tracked = (
            torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and (
                source.requires_grad
                or target.requires_grad
                or any(p.requires_grad for p in decoder.parameters())
            )
        )
        with torch.inference_mode(False), torch.enable_grad():
            # A separate point makes this a local partial. Its target stays
            # fixed for this derivative but participates in outer derivatives.
            point = source.clone() if tracked else source.detach().clone()
            point.requires_grad_(True)
            prediction = decoder(point)
            error = self._error(prediction, target, padding)
            self._validator.validate_error(error)
            (gradient,) = torch.autograd.grad(
                error, point, create_graph=tracked, allow_unused=True
            )
        self._validator.validate_gradient(gradient)
        return prediction if tracked else prediction.detach(), gradient

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> CorrectionSweep:
        state = cast(PredictiveCorrectionState, recurrent_state)
        # Both feedback signals are determined at the OLD representations.
        _, lower_gradient = self._predict(
            self.lower_predictor, state.lower, state.fixed_input, state.padding
        )
        feedback, upper_gradient = self._predict(
            self.upper_predictor, state.hidden, state.lower, state.padding
        )
        lower_drive = self._drive(
            state, state.fixed_input, upper=False, target_state=target_state
        )
        lower = (
            self.lower_weight * lower_drive.hidden
            + self.feedback_weight * feedback
            + (1.0 - self.lower_weight - self.feedback_weight) * state.lower
            - self.lower_step * lower_gradient
        )
        lower = self._valid(lower, state.padding)
        self._validator.validate_level(lower, state.lower)
        # Only the feedforward branch of the upper correction sees the new lower level.
        upper_drive = self._drive(state, lower, upper=True, target_state=target_state)
        upper = (
            self.upper_weight * upper_drive.hidden
            + (1.0 - self.upper_weight) * state.hidden
            - self.upper_step * upper_gradient
        )
        upper = self._valid(upper, state.padding)
        self._validator.validate_level(upper, state.hidden)
        return CorrectionSweep(
            hidden=upper,
            lower=lower,
            context=upper_drive,
            loss=LayerState.sum_losses(state.loss, lower_drive.loss, upper_drive.loss),
        )

    def update_state(
        self,
        recurrent_state: StandardRecurrentState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> PredictiveCorrectionState:
        sweep = cast(CorrectionSweep, output_state)
        public = replace(sweep.context, hidden=sweep.hidden, loss=sweep.loss)
        updated = super().update_state(
            recurrent_state, public, tracks_gradients, observe_transition
        )
        return replace(cast(PredictiveCorrectionState, updated), lower=sweep.lower)
