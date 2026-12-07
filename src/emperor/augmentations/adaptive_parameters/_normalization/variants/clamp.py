import torch
from torch import Tensor, nn


class ClampNormalization(nn.Module):
    def forward(self, vectors: Tensor, clamp_limit: Tensor) -> Tensor:
        clamp_limit_magnitude = clamp_limit.abs()
        return torch.clamp(vectors, -clamp_limit_magnitude, clamp_limit_magnitude)
