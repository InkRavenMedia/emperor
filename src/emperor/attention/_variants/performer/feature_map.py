from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.attention._config import PerformerAttentionConfig


class FavorFeatureMap(Module):
    """Positive Gaussian orthogonal features shared by every query and key."""

    projection_matrix: Tensor
    generator_state: Tensor
    redraw_count: Tensor

    def __init__(self, head_dim: int, cfg: "PerformerAttentionConfig") -> None:
        super().__init__()
        self.head_dim = head_dim
        self.feature_count = 64 if cfg.feature_count is None else cfg.feature_count
        self.input_scale = head_dim**-0.25
        self.output_scale = self.feature_count**-0.5
        self.floor = 0.0 if cfg.feature_epsilon is None else float(cfg.feature_epsilon)
        seed = 0 if cfg.feature_seed is None else cfg.feature_seed
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.register_buffer("projection_matrix", self.__draw(generator))
        self.register_buffer("generator_state", generator.get_state())
        self.register_buffer(
            "redraw_count", torch.zeros((), dtype=torch.int64, device="cpu")
        )

    def __draw(self, generator: torch.Generator) -> Tensor:
        # A thin QR avoids a square matrix when there are fewer features than channels.
        width, count = self.head_dim, self.feature_count
        blocks = (count + width - 1) // width
        normals = torch.randn(
            blocks,
            width,
            min(count, width),
            dtype=torch.float64,
            device="cpu",
            generator=generator,
        )
        rows = self.orthogonal_rows(normals).reshape(-1, width)[:count]
        gaussian = torch.randn(
            count, width, dtype=torch.float64, device="cpu", generator=generator
        )
        radii = gaussian.square().sum(dim=-1, keepdim=True).sqrt()
        return rows * radii

    @staticmethod
    def orthogonal_rows(normals: Tensor) -> Tensor:
        # Correct the arbitrary column signs of thin Q. A zero diagonal of
        # R still needs a unit sign to retain the corresponding direction.
        packed, reflectors = torch.geqrf(normals)
        directions = torch.orgqr(packed, reflectors)
        diagonal = packed.diagonal(dim1=-2, dim2=-1)
        signs = torch.ones_like(diagonal).copysign_(diagonal)
        return directions.transpose(-2, -1) * signs.unsqueeze(-1)

    def redraw(self) -> None:
        # Replace the buffers so a pending backward still sees the previous sample.
        # Redraw during evaluation must also produce a usable training tensor.
        with torch.inference_mode(False):
            generator = torch.Generator(device="cpu").set_state(
                self.generator_state.cpu()
            )
            self.projection_matrix = self.__draw(generator).to(self.projection_matrix)
            self.generator_state = generator.get_state().to(self.generator_state.device)
            self.redraw_count = self.redraw_count + 1

    def forward(self, features: Tensor) -> Tensor:
        # Bound only per-coordinate extremes. A shared key maximum could leak
        # information across padded or future positions through either epsilon.
        double = features.dtype == torch.float64
        limit = 1e150 if double else 1e15
        scaled = (features * self.input_scale).clamp(-limit, limit)
        logits = scaled @ self.projection_matrix.to(scaled).T
        logits = logits - 0.5 * scaled.square().sum(dim=-1, keepdim=True)
        positive = logits.clamp_max(320.0 if double else 40.0).exp()
        return (positive + self.floor) * self.output_scale
