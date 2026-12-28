from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.nn.functional import pad

from emperor.layers._composition.recurrent.validation.multi_rate import (
    MultiRateValidator,
)
from emperor.layers._composition.recurrent.variants.multi_rate.state import (
    MultiRateState,
)
from emperor.layers._composition.recurrent.variants.reasoning import (
    ReasoningStep,
)

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.multi_rate.config import (
        MultiRateRecurrentConfig,
    )
    from emperor.layers._composition.recurrent.variants.standard.state import (
        StandardRecurrentState,
    )
    from emperor.layers._state import LayerState


class MultiRateStep(ReasoningStep):
    VALIDATOR = MultiRateValidator
    initial_state: Tensor

    def __init__(self, cfg: MultiRateRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.register_buffer(
            "initial_state",
            MultiRateState.new_initial_buffer(
                width, cast(float, cfg.initialization_standard_deviation)
            ),
        )
        self.rms_epsilon = cast(float, cfg.rms_epsilon)
        self.jitter_factor = cast(float, cfg.jitter_factor)
        minimum_rate = cast(float, cfg.minimum_rate)
        cutoff = cfg.slow_readout_threshold
        if cutoff is None:
            cutoff = math.sqrt(minimum_rate)
        self.nominal_rates = tuple(
            minimum_rate ** (channel / (width - 1)) for channel in range(width)
        )
        self.fast_channels = sum(
            rate > cutoff * (1 + 1e-6) for rate in self.nominal_rates
        )

    def _rates(self, working: Tensor) -> Tensor:
        rates = working.new_tensor(self.nominal_rates)
        if not self.training or self.jitter_factor == 1:
            return rates
        axis = self._batch_axis(working)
        shape = [1] * working.ndim
        shape[axis] = working.size(axis)
        uniform = torch.rand(shape, device=working.device, dtype=working.dtype)
        exponent = self.jitter_factor ** (2 * uniform - 1)
        return rates.pow(exponent)

    def _normalize(self, values: Tensor) -> Tensor:
        return (
            values
            * (values.square().mean(dim=-1, keepdim=True) + self.rms_epsilon).rsqrt()
        )

    def _readout(self, working: Tensor) -> Tensor:
        slow = self._normalize(working[..., self.fast_channels :])
        return pad(slow, (self.fast_channels, 0))

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> MultiRateState:
        hidden = state.hidden
        precision = torch.promote_types(hidden.dtype, torch.float32)
        working = self.initial_state.to(dtype=precision).expand_as(hidden)
        return MultiRateState(
            fixed_input=hidden,
            context_state=state,
            hidden=self._readout(working).to(hidden.dtype),
            working=working,
            rates=self._rates(working),
            loss=state.loss if include_caller_loss else None,
            transition_index=0,
            residual_state=self.pipeline.new_recurrent_residual_state(
                working.to(hidden.dtype)
            ),
        )

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> LayerState:
        recurrent_state = cast(MultiRateState, recurrent_state)
        fixed = recurrent_state.fixed_input
        working = recurrent_state.working
        inputs = self._normalize(working).to(fixed.dtype) + fixed
        return self.pipeline.process_recurrent_transition(
            recurrent_state.layer_state_for_transition(inputs),
            run_model=self._run_block,
            recurrent_state=recurrent_state,
            previous_hidden=working.to(fixed.dtype),
            target_state=target_state,
        )

    def update_state(
        self,
        recurrent_state: StandardRecurrentState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> MultiRateState:
        recurrent_state = cast(MultiRateState, recurrent_state)
        previous = output_state.align_recurrent_hidden(
            recurrent_state.working, source_state=recurrent_state.context_state
        )
        rates = recurrent_state.rates
        working = (1 - rates) * previous + rates * output_state.hidden
        readout = replace(
            output_state, hidden=self._readout(working).to(output_state.hidden.dtype)
        )
        updated = super().update_state(
            recurrent_state, readout, tracks_gradients, observe_transition
        )
        return replace(cast(MultiRateState, updated), working=working)
