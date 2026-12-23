from math import expm1, log, sqrt

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.layers._pipeline.delegates.validation import (
    ElementwiseNormalizationValidator,
)


class ElementwiseNormalization(nn.Module):
    VALIDATOR = ElementwiseNormalizationValidator

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension
        self.weight = nn.Parameter(torch.ones(dimension))
        self.bias = nn.Parameter(torch.zeros(dimension))

    def forward(self, hidden: Tensor) -> Tensor:
        self.VALIDATOR.validate_forward_input(hidden, self.dimension)
        input_dtype = hidden.dtype
        if input_dtype in (torch.float16, torch.bfloat16):
            hidden = hidden.float()
        transformed = self._transform(hidden)
        output = transformed * self.weight.to(dtype=hidden.dtype)
        output = output + self.bias.to(dtype=hidden.dtype)
        return output.to(dtype=input_dtype)

    def _transform(self, hidden: Tensor) -> Tensor:
        raise NotImplementedError


class DynamicTanh(ElementwiseNormalization):
    def __init__(self, dimension: int) -> None:
        super().__init__(dimension)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def _transform(self, hidden: Tensor) -> Tensor:
        return torch.tanh(self.alpha.to(dtype=hidden.dtype) * hidden)


class DynamicErf(ElementwiseNormalization):
    def __init__(self, dimension: int) -> None:
        super().__init__(dimension)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.shift = nn.Parameter(torch.tensor(0.0))

    def _transform(self, hidden: Tensor) -> Tensor:
        scaled = self.alpha.to(dtype=hidden.dtype) * hidden
        return torch.erf(scaled + self.shift.to(dtype=hidden.dtype))


class DynamicISRU(ElementwiseNormalization):
    def __init__(self, dimension: int) -> None:
        super().__init__(dimension)
        self.raw_beta = nn.Parameter(torch.tensor(log(expm1(4.0))))
        self.output_scale = sqrt(dimension)

    def _transform(self, hidden: Tensor) -> Tensor:
        beta = F.softplus(self.raw_beta.to(dtype=hidden.dtype)).clamp_min(1e-5)
        denominator = torch.hypot(hidden, beta.sqrt())
        return (hidden / denominator) * self.output_scale
