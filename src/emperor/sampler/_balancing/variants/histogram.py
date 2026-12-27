from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.sampler._balancing.base import BiasBalance
from emperor.sampler._balancing.validation import BalanceConfigValidator


@dataclass(frozen=True)
class HistogramBalanceConfig:
    VALIDATOR = BalanceConfigValidator

    bins: int = 1000

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_histogram_bins(self.bins)

    def build(self, width: int, k: int) -> "HistogramBalance":
        return HistogramBalance(width, k, self)


class HistogramBalance(BiasBalance):
    live_normalization = True

    def __init__(self, width: int, k: int, cfg: HistogramBalanceConfig) -> None:
        super().__init__(width)
        self.cfg = cfg
        self.k = k

    def observation(self, ranked: Tensor, scores: Tensor, indices: Tensor) -> Tensor:
        cutoff = ranked.topk(self.k + 1, dim=1).values[:, -1:]
        return cutoff - scores

    def update(self, observation: Tensor) -> None:
        lower = self.bias.min() - 1
        width = (self.bias.max() + 1 - lower) / self.cfg.bins
        bins = ((observation - lower) / width).long().clamp_(0, self.cfg.bins - 1)
        histogram = bins.new_zeros(self.cfg.bins, self.bias.numel())
        histogram.scatter_add_(0, bins, torch.ones_like(bins))
        cumulative = histogram.cumsum(dim=0)
        quota = observation.shape[0] * self.k / self.bias.numel()
        selected = (cumulative < quota).sum(dim=0, keepdim=True)
        count = histogram.gather(0, selected)
        before = cumulative.gather(0, selected) - count
        fraction = ((quota - before.to(width.dtype)) / count).clamp(0, 1)
        target = lower + (selected + fraction).squeeze(0) * width
        self.bias.copy_(target - target.mean())
