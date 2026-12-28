from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.sampler._balancing.base import RoutingBatch, RoutingPolicy
from emperor.sampler._selection.validation import SelectionConfigValidator


@dataclass(frozen=True)
class PriceSelectionConfig:
    VALIDATOR = SelectionConfigValidator

    iterations: int = 14

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_price_iterations(self.iterations)

    def build(self, width: int) -> "PriceSelection":
        return PriceSelection(width, self)


class PriceSelection(RoutingPolicy):
    prices: Tensor

    def __init__(self, width: int, cfg: PriceSelectionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("prices", torch.zeros(width))

    def forward(
        self, logits: Tensor, k: int, mask: Tensor | None, normalize: bool
    ) -> tuple[Tensor, Tensor | None]:
        scores = logits.softmax(dim=1)
        if k == logits.size(1) and k > 1:
            return scores, None
        prices = self.prices
        if self.training and torch.is_grad_enabled() and k < logits.size(1):
            prices = RoutingBatch.starting_prices(self, prices)
            from emperor.supervision import SupervisionContext

            groups = SupervisionContext.groups_for(logits.size(0))
            if groups is None:
                active = (
                    scores.detach()
                    if mask is None
                    else scores.detach()[mask[:, 0] != 0]
                )
                if active.shape[0]:
                    prices = self.__solve(active, k, prices)
                    RoutingBatch.record(self, prices.unsqueeze(0))
            else:
                initial = prices
                prices = initial.expand_as(scores).clone()
                for group in groups.unique():
                    selected = groups == group
                    valid = selected if mask is None else selected & (mask[:, 0] != 0)
                    if valid.any():
                        solved = self.__solve(scores.detach()[valid], k, initial)
                        prices[selected] = solved
                        if group == 0:
                            RoutingBatch.record(self, solved.unsqueeze(0))
        indices = (scores.detach() - prices).argsort(
            dim=1, descending=True, stable=True
        )[:, :k]
        values = scores.gather(1, indices)
        if normalize and k > 1:
            values = logits.gather(1, indices).softmax(dim=1)
        return values, indices

    def __solve(self, scores: Tensor, k: int, prices: Tensor) -> Tensor:
        rows, columns = scores.shape
        column_rank = (rows * k) // columns + 1
        for _ in range(self.cfg.iterations):
            row_cutoff = (scores - prices).topk(k + 1, dim=1).values[:, -1:]
            offers = scores - row_cutoff.clamp_min(0)
            prices = offers.topk(column_rank, dim=0).values[-1].clamp_min(0)
        return prices

    def update(self, observation: Tensor) -> None:
        self.prices.copy_(observation[-1])
