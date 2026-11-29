import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._decay.base import DecayAbstract
from emperor.augmentations.adaptive_parameters._decay.validation import (
    BoundedDecayValidator,
)


class MultiplicativeDecay(DecayAbstract):
    VALIDATOR = BoundedDecayValidator

    def compute_factor(self, current_decay_step: Tensor) -> Tensor:
        per_step_retention_factor = 1.0 - self.decay_rate
        multiplicative_decay_base = current_decay_step.new_tensor(
            per_step_retention_factor
        )
        multiplicative_decay_factor = torch.pow(
            multiplicative_decay_base,
            current_decay_step,
        )
        return multiplicative_decay_factor
