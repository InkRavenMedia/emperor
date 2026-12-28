import torch
from torch import Tensor

from emperor.nn import Module


class EluFeatureMap(Module):
    def forward(self, features: Tensor) -> Tensor:
        return torch.where(features >= 0, features + 1, features.clamp_max(0).exp())
