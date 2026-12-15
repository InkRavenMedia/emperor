from dataclasses import dataclass

from torch import Tensor

from emperor.sampler._balancing.base import BiasBalance, GainConfig


@dataclass(frozen=True)
class IntegralBalanceConfig(GainConfig):
    def build(self, width: int, k: int) -> "IntegralBalance":
        return IntegralBalance(width, self.gain)


class IntegralBalance(BiasBalance):
    def __init__(self, width: int, gain: float) -> None:
        super().__init__(width)
        self.gain = gain

    def scores(self, logits: Tensor) -> Tensor:
        return logits.softmax(dim=1)

    def update(self, observation: Tensor) -> None:
        self.bias.add_(self.relative_error(observation), alpha=self.gain)
