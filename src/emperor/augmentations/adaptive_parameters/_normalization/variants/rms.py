import torch
from torch import Tensor, nn


class RMSNormalization(nn.Module):
    def forward(self, vectors: Tensor, _clamp_limit: Tensor) -> Tensor:
        (
            accumulator_vectors,
            maximum_magnitude,
            magnitude_scaled_vectors,
            contains_nonzero_value,
        ) = self.__scale_vectors_by_maximum_magnitude(vectors)
        scaled_squared_mean = magnitude_scaled_vectors.square().mean(
            dim=-1,
            keepdim=True,
        )
        stable_scaled_squared_mean = torch.where(
            contains_nonzero_value,
            scaled_squared_mean,
            torch.ones_like(scaled_squared_mean),
        )
        scaled_root_mean_square = stable_scaled_squared_mean.sqrt()
        root_mean_square = maximum_magnitude * scaled_root_mean_square
        minimum_root_mean_square = max(1e-8, torch.finfo(vectors.dtype).tiny)
        normalized_vectors = accumulator_vectors / (
            root_mean_square + minimum_root_mean_square
        )
        return normalized_vectors.to(dtype=vectors.dtype)

    @staticmethod
    def __scale_vectors_by_maximum_magnitude(
        vectors: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if vectors.dtype in (torch.float16, torch.bfloat16):
            accumulator_vectors = vectors.float()
        else:
            accumulator_vectors = vectors
        maximum_magnitude = accumulator_vectors.abs().amax(
            dim=-1,
            keepdim=True,
        )
        contains_nonzero_value = maximum_magnitude > 0
        safe_maximum_magnitude = torch.where(
            contains_nonzero_value,
            maximum_magnitude,
            torch.ones_like(maximum_magnitude),
        )
        magnitude_scaled_vectors = accumulator_vectors / safe_maximum_magnitude
        return (
            accumulator_vectors,
            maximum_magnitude,
            magnitude_scaled_vectors,
            contains_nonzero_value,
        )
