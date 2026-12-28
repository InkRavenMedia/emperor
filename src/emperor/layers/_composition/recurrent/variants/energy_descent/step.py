from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields, replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.energy_descent import (
    EnergyDescentValidator,
)
from emperor.layers._composition.recurrent.variants.energy_descent.state import (
    EnergyDescentState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.energy_descent.config import (
        EnergyDescentRecurrentConfig,
    )
    from emperor.layers._composition.recurrent.variants.standard import (
        StandardRecurrentState,
    )


class EnergyDescentStep(ReasoningStep):
    VALIDATOR = EnergyDescentValidator

    def __init__(self, cfg: EnergyDescentRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.energy_head = (
            # A final additive bias vanishes from the state derivative.
            nn.Sequential(
                nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1, bias=False)
            )
            if cfg.energy_head_config is None
            else RecurrentProjection(cfg.energy_head_config, width, 1)
        )
        self.step_size = cfg.step_size
        self.noise_scale = cfg.noise_scale
        self.initial_scale = cfg.initialization_standard_deviation
        self.joint_projection = cfg.projection_over_sequence_flag
        self.requires_sequence_input = (
            self.requires_sequence_input or self.joint_projection
        )
        self.epsilon = cfg.rms_epsilon

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> EnergyDescentState:
        fixed = state.hidden
        axis = self._batch_axis(fixed)
        layout = RecurrentSequenceLayout(replace(state, hidden=fixed.movedim(axis, 0)))
        cast(type[EnergyDescentValidator], self.VALIDATOR).validate_layout(layout)
        padding = layout.token_padding_mask()
        if padding is not None:
            padding = padding.movedim(0, axis).unsqueeze(-1)
        initial = (
            torch.randn_like(fixed) * self.initial_scale
            if self.initial_scale
            else torch.zeros_like(fixed)
        )
        if padding is not None:
            initial = initial.masked_fill(padding, 0)
        return EnergyDescentState(
            fixed_input=fixed,
            context_state=state,
            hidden=initial,
            loss=state.loss if include_caller_loss else None,
            transition_index=0,
            residual_state=self.pipeline.new_recurrent_residual_state(initial),
            padding=padding,
        )

    def _normalize(self, hidden: Tensor) -> Tensor:
        return hidden * (hidden.square().mean(-1, keepdim=True) + self.epsilon).rsqrt()

    def _project(self, value: Tensor, padding: Tensor | None) -> Tensor:
        if padding is not None:
            value = value.masked_fill(padding, 0)
        if not self.joint_projection or value.ndim == 2:
            return self._normalize(value)
        batch = self._batch_axis(value)
        axes = tuple(i for i in range(value.ndim) if i != batch)
        squares = value.square()
        if padding is None:
            mean = squares.mean(axes, keepdim=True)
        else:
            sites = (~padding).sum(axes, keepdim=True).clamp_min(1)
            mean = squares.sum(axes, keepdim=True) / (sites * value.size(-1))
        return value * (mean + self.epsilon).rsqrt()

    @staticmethod
    def _ordinary_context(state: LayerState) -> LayerState:
        # A mask or encoder tensor created inside inference_mode cannot be
        # saved for the local backward pass. Preserve the caller's objects.
        copies = {
            field.name: value.clone()
            for field in fields(state)
            if isinstance(value := getattr(state, field.name), Tensor)
            and value.is_inference()
        }
        return replace(state, **copies) if copies else state

    def _differentiate_energy(
        self,
        recurrent_state: EnergyDescentState,
        target_state: StandardRecurrentState | None,
        point: Tensor,
        tracked: bool,
    ) -> tuple[LayerState, Tensor]:
        if point.is_inference():
            point = point.clone()
        point.requires_grad_(True)
        padding = recurrent_state.padding
        if padding is not None and padding.is_inference():
            padding = padding.clone()
        fixed = recurrent_state.fixed_input
        latent = point.to(fixed.dtype)
        conditioned = latent + fixed
        if padding is not None:
            conditioned = conditioned.masked_fill(padding, 0)
        source = replace(
            recurrent_state.layer_state_for_transition(conditioned), loss=None
        )
        if (
            not tracked
            and target_state is None
            and recurrent_state.residual_state is not None
        ):
            # Local autograd consumes the probe's graph. Advance the persistent
            # residual history with detached values, as at a depth handoff.
            target_state = recurrent_state
            recurrent_state = cast(EnergyDescentState, self.fork(recurrent_state))
        output = self.pipeline.process_recurrent_transition(
            self._ordinary_context(source),
            run_model=self._run_block,
            recurrent_state=recurrent_state,
            previous_hidden=latent,
            target_state=target_state,
        )
        scores = self.energy_head(output.hidden)
        if padding is not None:
            scores = scores.masked_fill(padding, 0)
        energy = scores.sum(dtype=point.dtype)
        validator = cast(type[EnergyDescentValidator], self.VALIDATOR)
        validator.validate_energy(energy, point, output.hidden)
        (gradient,) = torch.autograd.grad(
            energy, point, create_graph=tracked, allow_unused=True
        )
        validator.validate_gradient(gradient)
        return output, gradient

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> LayerState:
        recurrent_state = cast(EnergyDescentState, recurrent_state)
        hidden = recurrent_state.hidden
        precision = torch.promote_types(hidden.dtype, torch.float32)
        point = self._normalize(hidden.to(precision))
        if self.noise_scale:
            point = point + self.noise_scale * torch.randn_like(point)

        # The local derivative is with respect to the perturbed point, not
        # the previous state. Tracked ticks also need mixed second derivatives.
        tracked = torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            sdpa_kernel(SDPBackend.MATH) if tracked else nullcontext(),
        ):
            output, gradient = self._differentiate_energy(
                recurrent_state, target_state, point, tracked
            )
        next_point = point - self.step_size * gradient
        projected = self._project(next_point, recurrent_state.padding)
        loss = output.loss
        if not tracked:
            output = output.detach_recurrent_context()
            if loss is not None:
                loss = loss.detach()
        return replace(
            output,
            hidden=projected.to(hidden.dtype),
            loss=LayerState.sum_losses(recurrent_state.loss, loss),
        )
