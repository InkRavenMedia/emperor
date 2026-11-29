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

    def compute_factor(self, current_decay_step: Tensor) -> Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} must implement compute_factor()."
        )
