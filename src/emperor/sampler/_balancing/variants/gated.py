from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.sampler._balancing.base import BiasBalance, GainConfig


@dataclass(frozen=True)
class GatedBalanceConfig(GainConfig):
    gain: float = 0.006
    derivative_gain: float = 0.006

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_gain(self.derivative_gain)

    def build(self, width: int, k: int) -> "GatedBalance":
        return GatedBalance(width, self)


class GatedBalance(BiasBalance):
    previous_error: Tensor
    live_normalization = True

    def __init__(self, width: int, cfg: GatedBalanceConfig) -> None:
        super().__init__(width)
        self.cfg = cfg
        self.register_buffer("previous_error", torch.zeros(width))

    def update(self, observation: Tensor) -> None:
        error = self.relative_error(observation)
        delta = error - self.previous_error
        worsening = self.previous_error * delta > 0
        self.bias.add_(
            self.cfg.gain * error + self.cfg.derivative_gain * worsening * delta
        )
        self.bias.sub_(self.bias.mean())
        self.previous_error.copy_(error)
