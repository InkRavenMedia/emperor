import torch
from torch import Tensor, nn


class L2Normalization(nn.Module):
    def forward(self, vectors: Tensor, _clamp_limit: Tensor) -> Tensor:
        (
            accumulator_vectors,
            maximum_magnitude,
            magnitude_scaled_vectors,
            contains_nonzero_value,
        ) = self.__scale_vectors_by_maximum_magnitude(vectors)
        squared_magnitude_scaled_vectors = magnitude_scaled_vectors.square()
        scaled_squared_l2_norm = squared_magnitude_scaled_vectors.sum(
            dim=-1,
            keepdim=True,
        )
        stable_scaled_squared_l2_norm = torch.where(
            contains_nonzero_value,
            scaled_squared_l2_norm,
            torch.ones_like(scaled_squared_l2_norm),
        )
        scaled_l2_norm = stable_scaled_squared_l2_norm.sqrt()
        l2_norm = maximum_magnitude * scaled_l2_norm

        finite_l2_norm = torch.isfinite(l2_norm)
        safe_l2_norm = torch.where(
            finite_l2_norm,
            l2_norm,
            torch.ones_like(l2_norm),
        )
        minimum_l2_norm = max(1e-12, torch.finfo(vectors.dtype).tiny)
        normalized_by_l2_norm = accumulator_vectors / safe_l2_norm.clamp_min(
            minimum_l2_norm
        )
        normalized_by_scaled_l2_norm = magnitude_scaled_vectors / scaled_l2_norm
        normalized_vectors = torch.where(
            finite_l2_norm, normalized_by_l2_norm, normalized_by_scaled_l2_norm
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
