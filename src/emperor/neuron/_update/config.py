from __future__ import annotations

import sys
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from typing import TYPE_CHECKING

from torch.optim import SGD, Adam, AdamW, Optimizer

from emperor.config import BaseOptions

from .validation import VisitOptimizerConfigValidator

if TYPE_CHECKING:
    from torch.nn import Parameter


class NeuronOptimizerOptions(BaseOptions):
    ADAM = 0
    SGD = 1
    ADAMW = 2


@dataclass(frozen=True, slots=True)
class VisitOptimizerConfig:
    VALIDATOR = VisitOptimizerConfigValidator

    optimizer_option: NeuronOptimizerOptions = NeuronOptimizerOptions.ADAM
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    gradient_clip_val: float | None = None
    warmup_steps: int = 0
    decay_rate: float = 1.0

    def validate(self) -> None:
        self.VALIDATOR.validate(self)

    def rate(self, step: int) -> float:
        if step <= self.warmup_steps:
            product = self.learning_rate * step
            if product > sys.float_info.max:
                return self.learning_rate * (step / self.warmup_steps)
            return product / self.warmup_steps

        elapsed = step - max(1, self.warmup_steps)
        factor = self.decay_rate**elapsed
        if factor < sys.float_info.min and self.learning_rate > 1:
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
