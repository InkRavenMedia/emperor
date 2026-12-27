import torch
from torch import Tensor

from emperor.nn import Module


class EluFeatureMap(Module):
    """ELU(x) + 1, evaluating the negative branch without cancellation."""

    def forward(self, features: Tensor) -> Tensor:
        # Keep the inactive exponential finite even for very large positive inputs.
        return torch.where(features >= 0, features + 1, features.clamp_max(0).exp())
