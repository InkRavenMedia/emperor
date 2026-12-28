from copy import deepcopy
from typing import cast

import torch
from torch import Tensor, nn

from emperor.nn import ForwardSchedule, ForwardScheduleCounterOptions

from .config import DecayConfig
from .validation import DecayValidator


class DecayAbstract(nn.Module):
    VALIDATOR = DecayValidator

    def __init__(self, cfg: DecayConfig, overrides: DecayConfig | None = None) -> None:
        super().__init__()
        self.cfg = (
            cast(DecayConfig, deepcopy(cfg).update(overrides))
            if overrides is not None
            else cfg
        )
        self.VALIDATOR.validate_config(self.cfg)
        self.decay_rate = cast(float, self.cfg.decay_rate)
        self.decay_warmup_batches = self.cfg.decay_warmup_batches or 0
        self.register_buffer("decay_step", torch.zeros(1))
        self.register_buffer("warmup_step", torch.zeros(1))
        self.schedule = ForwardSchedule(self)

    def forward(self, parameters: Tensor) -> Tensor:
        calls = self.schedule.independent_calls()
        if self.training and calls is not None:
            return self.__decay_per_call(parameters, *calls)

        warmup_counter = ForwardScheduleCounterOptions.WARMUP_STEP
        warmup_step = self.schedule.run_value(warmup_counter)
        if warmup_step < self.decay_warmup_batches:
            if self.training:
                self.schedule.set_run_value(warmup_counter, warmup_step + 1)
            return parameters

        decay_counter = ForwardScheduleCounterOptions.DECAY_STEP
        decay_step = self.schedule.run_value(decay_counter)
        factor = self.compute_factor(decay_step)
        if self.training:
            self.schedule.set_run_value(decay_counter, decay_step + 1)
        return parameters * factor

    def __decay_per_call(
        self, parameters: Tensor, count: int, rows_per_call: int
    ) -> Tensor:
        warmup_counter = ForwardScheduleCounterOptions.WARMUP_STEP
        decay_counter = ForwardScheduleCounterOptions.DECAY_STEP
        warmup_step = self.schedule.run_value(warmup_counter)
        decay_step = self.schedule.run_value(decay_counter)
        offsets = torch.arange(count + 1, device=decay_step.device)
        warmup_steps = self.__advance_steps(warmup_step, offsets)
        in_warmup = warmup_steps[:-1] < self.decay_warmup_batches
        warmup_calls = in_warmup.sum().view(1)
        decay_offsets = (offsets - warmup_calls).clamp_min(0)
        decay_steps = self.__advance_steps(decay_step, decay_offsets)
        factors = torch.where(in_warmup, 1.0, self.compute_factor(decay_steps[:-1]))
        self.schedule.set_run_value(
            warmup_counter, warmup_steps.gather(0, warmup_calls)
        )
        self.schedule.set_run_value(decay_counter, decay_steps[-1:])
        row_factors = factors.repeat_interleave(rows_per_call)
        from emperor.supervision import SupervisionContext

        scope = SupervisionContext.current()
        if scope is not None and scope.batch_size == row_factors.numel():
            row_factors = row_factors[scope.rows % scope.batch_size]
        return parameters * row_factors.view(-1, *([1] * parameters.ndim))

    @staticmethod
    def __advance_steps(step: Tensor, offsets: Tensor) -> Tensor:
        last_consecutive_integer = 2.0 / torch.finfo(step.dtype).eps
        available_steps = (last_consecutive_integer - step).clamp_min(0)
        return step + torch.minimum(offsets, available_steps)

    def compute_factor(self, current_decay_step: Tensor) -> Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} must implement compute_factor()."
        )
