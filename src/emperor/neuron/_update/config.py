from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from typing import TYPE_CHECKING

from torch.optim import SGD, Adam, AdamW, Optimizer

from emperor.config import BaseOptions

if TYPE_CHECKING:
    from torch.nn import Parameter


class NeuronOptimizerOptions(BaseOptions):
    ADAM = 0
    SGD = 1
    ADAMW = 2


@dataclass(frozen=True, slots=True)
class VisitOptimizerConfig:
    optimizer_option: NeuronOptimizerOptions = NeuronOptimizerOptions.ADAM
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    gradient_clip_val: float | None = None
    warmup_steps: int = 0
    decay_rate: float = 1.0

    def validate(self) -> None:
        if type(self.optimizer_option) is not NeuronOptimizerOptions:
            raise TypeError("optimizer_option requires a NeuronOptimizerOptions value.")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer.")
        for name, value in (
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
            ("gradient_clip_val", self.gradient_clip_val),
            ("decay_rate", self.decay_rate),
        ):
            if value is None and name == "gradient_clip_val":
                continue
            if (
                value is None
                or type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite nonnegative number.")
        if not 0 < self.decay_rate <= 1:
            raise ValueError("decay_rate must be in (0, 1].")

    def rate(self, step: int) -> float:
        """Return the learning rate for a one-based private optimizer step."""
        if step <= self.warmup_steps:
            product = self.learning_rate * step
            if product > sys.float_info.max:
                return self.learning_rate * (step / self.warmup_steps)
            return product / self.warmup_steps

        elapsed = step - max(1, self.warmup_steps)
        factor = self.decay_rate**elapsed
        if factor < sys.float_info.min and self.learning_rate > 1:
            # Scaling a subnormal or rounded-to-zero factor loses digits
            # even when the final rate is well within the float range.
            with localcontext(Context(prec=50)):
                return float(
                    Decimal(self.learning_rate) * Decimal(self.decay_rate) ** elapsed
                )
        return self.learning_rate * factor

    def build(self, parameters: tuple[Parameter, ...]) -> Optimizer:
        algorithm = {
            NeuronOptimizerOptions.ADAM: Adam,
            NeuronOptimizerOptions.SGD: SGD,
            NeuronOptimizerOptions.ADAMW: AdamW,
        }[self.optimizer_option]
        return algorithm(
            parameters, lr=self.learning_rate, weight_decay=self.weight_decay
        )
