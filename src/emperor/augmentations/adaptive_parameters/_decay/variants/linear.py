import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._decay.base import DecayAbstract
from emperor.augmentations.adaptive_parameters._decay.validation import (
    BoundedDecayValidator,
)


class LinearDecay(DecayAbstract):
    VALIDATOR = BoundedDecayValidator

    def compute_factor(self, current_decay_step: Tensor) -> Tensor:
        unbounded_linear_decay_factor = 1.0 - self.decay_rate * current_decay_step
        nonnegative_linear_decay_factor = torch.clamp(
            unbounded_linear_decay_factor, min=0.0
        )
        return nonnegative_linear_decay_factor
