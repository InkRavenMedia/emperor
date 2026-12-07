import torch
from torch import Tensor, nn


class SoftsignNormalization(nn.Module):
    def forward(self, vectors: Tensor, _clamp_limit: Tensor) -> Tensor:
        return torch.nn.functional.softsign(vectors)
