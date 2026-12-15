from dataclasses import dataclass

from torch import Tensor

from emperor.sampler._balancing.base import BiasBalance, GainConfig


@dataclass(frozen=True)
class SignBalanceConfig(GainConfig):
    def build(self, width: int, k: int) -> "SignBalance":
        return SignBalance(width, self.gain)


class SignBalance(BiasBalance):
    def __init__(self, width: int, gain: float) -> None:
        super().__init__(width)
        self.gain = gain

    def update(self, observation: Tensor) -> None:
        counts = self.counts(observation)
        direction = (counts.sum() - counts.numel() * counts).sign()
        self.bias.add_(direction, alpha=self.gain)
