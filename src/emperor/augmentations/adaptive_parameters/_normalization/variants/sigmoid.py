import torch
from torch import Tensor, nn


class SigmoidNormalization(nn.Module):
    def forward(self, vectors: Tensor, _clamp_limit: Tensor) -> Tensor:
        return torch.sigmoid(vectors) * 2 - 1
