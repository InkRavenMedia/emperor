from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn.functional import glu

from emperor.layers._composition.recurrent.variants.synchrony.state import (
    PairStatistics,
)


class PairAccumulator(nn.Module):
    """Discount selected pair products without allocating a dense neuron-by-neuron matrix."""

    indices: Tensor

    def __init__(self, count: int, offset: int) -> None:
        super().__init__()
        indices = torch.triu_indices(count, count) + offset
        self.register_buffer("indices", indices)
        self.decay = nn.Parameter(torch.zeros(indices.size(1)))

    def forward(
        self, activation: Tensor, previous: PairStatistics | None
    ) -> PairStatistics:
        precision = torch.promote_types(activation.dtype, torch.float32)
        left = activation.index_select(-1, self.indices[0]).to(precision)
        right = activation.index_select(-1, self.indices[1]).to(precision)
        products = left * right
        if previous is None:
            return PairStatistics(products, torch.ones_like(products))
        discount = torch.exp(-self.decay.to(precision).clamp(min=0))
        return PairStatistics(
            previous.numerator * discount + products, previous.mass * discount + 1
        )


class PrivateNeuronModels(nn.Module):
    """Each neuron owns independent temporal weights, tied across all ticks and sites."""

    def __init__(self, width: int, length: int, hidden_dim: int | None) -> None:
        super().__init__()
        self.first_weight = self._weights(width, length, hidden_dim or 1)
        self.first_bias = nn.Parameter(torch.zeros(width, self.first_weight.size(-1)))
        self.last_weight = self._weights(width, hidden_dim, 1) if hidden_dim else None
        self.last_bias = nn.Parameter(torch.zeros(width, 2)) if hidden_dim else None

    @staticmethod
    def _weights(width: int, inputs: int, outputs: int) -> nn.Parameter:
        bound = 1 / math.sqrt(inputs)
        return nn.Parameter(
            torch.empty(width, inputs, 2 * outputs).uniform_(-bound, bound)
        )

    def forward(self, history: Tensor) -> Tensor:
        pair = torch.einsum("...dm,dmh->...dh", history, self.first_weight)
        values = glu(pair + self.first_bias, dim=-1)
        if self.last_weight is not None and self.last_bias is not None:
            pair = torch.einsum("...dh,dhk->...dk", values, self.last_weight)
            values = glu(pair + self.last_bias, dim=-1)
        return values.squeeze(-1)
