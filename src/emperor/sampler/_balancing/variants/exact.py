from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.sampler._balancing.base import BiasBalance


@dataclass(frozen=True)
class ExactBalanceConfig:
    def build(self, width: int, k: int) -> "ExactBalance":
        return ExactBalance(width, k)


class ExactBalance(BiasBalance):
    def __init__(self, width: int, k: int) -> None:
        super().__init__(width)
        self.k = k

    def ranking_scores(self, logits: Tensor, scores: Tensor) -> Tensor:
        return logits

    def observation(self, ranked: Tensor, scores: Tensor, indices: Tensor) -> Tensor:
        cutoff = ranked.topk(self.k + 1, dim=1).values[:, -1:]
        return (cutoff - scores).to(torch.bfloat16)

    def update(self, observation: Tensor) -> None:
        rows, experts = observation.shape
        rank = (rows * self.k + experts - 1) // experts
        target = observation.float().kthvalue(rank, dim=0).values
        self.bias.copy_(target - target.mean())
