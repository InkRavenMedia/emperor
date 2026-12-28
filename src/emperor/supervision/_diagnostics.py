"""Optional detached health measurements scoped to one objective and one forward."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

if TYPE_CHECKING:

    class _GradientSource(Protocol):
        def register_hook(self, hook: Callable[[Tensor], None]) -> object: ...


class TermDiagnostics:
    """Observe the loss input, never a shared task tensor or an optimizer gradient."""

    def __init__(self, values: dict[str, Tensor], key: str, reference: Tensor) -> None:
        self.values = values
        self.key = key + "."
        zero = reference.new_zeros((), dtype=torch.float32)
        values[self.key + "variance"] = zero
        values[self.key + "gradient_norm"] = zero
        values[self.key + "gradient_finite"] = zero == 0
        self.observations = 0

    def observe(self, hidden: Tensor, selected: Tensor, gradient_input: Tensor) -> None:
        values = hidden.detach()[selected].float()
        if values.numel():
            variance = values.var(dim=0, correction=0).mean()
            key = self.key + "variance"
            self.observations += 1
            self.values[key] = self.values[key].lerp(variance, 1.0 / self.observations)
        if gradient_input.requires_grad:
            cast("_GradientSource", gradient_input).register_hook(self.__gradient)

    def __gradient(self, gradient: Tensor) -> None:
        gradient = gradient.detach().float()
        key = self.key + "gradient_norm"
        self.values[key] = torch.hypot(self.values[key], gradient.square().sum().sqrt())
        finite = self.key + "gradient_finite"
        self.values[finite] = self.values[finite] & gradient.isfinite().all()
