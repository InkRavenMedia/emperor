import torch
from torch import Tensor, nn


class SoftClampNormalization(nn.Module):
    def forward(self, vectors: Tensor, clamp_limit: Tensor) -> Tensor:
        clamp_limit_magnitude = clamp_limit.abs()
        minimum_safe_denominator = torch.finfo(vectors.dtype).eps
        safe_clamp_denominator = clamp_limit_magnitude.clamp_min(
            minimum_safe_denominator
        )
        scaled_vectors = vectors / safe_clamp_denominator
        return clamp_limit_magnitude * torch.tanh(scaled_vectors)
