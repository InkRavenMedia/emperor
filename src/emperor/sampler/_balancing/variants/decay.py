from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.sampler._balancing.base import GainConfig
from emperor.sampler._balancing.variants.integral import IntegralBalance


@dataclass(frozen=True)
class DecayBalanceConfig(GainConfig):
    square_root: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.square_root) is not bool:
            raise TypeError("square_root must be a bool.")

    def build(self, width: int, k: int) -> "DecayBalance":
        return DecayBalance(width, self)


class DecayBalance(IntegralBalance):
    steps: Tensor

    def __init__(self, width: int, cfg: DecayBalanceConfig) -> None:
        super().__init__(width, cfg.gain)
        self.cfg = cfg
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def update(self, observation: Tensor) -> None:
        counts = self.counts(observation).to(self.bias.dtype)
        self.steps.add_(1)
        divisor = self.steps.to(self.bias.dtype)
        if self.cfg.square_root:
            divisor = divisor.sqrt()
        self.bias.add_(self.gain * (counts.mean() - counts) / divisor)
