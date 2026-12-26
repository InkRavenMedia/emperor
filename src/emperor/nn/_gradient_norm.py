from __future__ import annotations

from collections.abc import Iterable
from math import isfinite

import torch
from torch import Tensor, nn


class GradientNorm:
    """Measure or clip a global L2 norm over dense, already-reduced gradients."""

    @classmethod
    @torch.no_grad()
    def measure(cls, gradients: Iterable[Tensor | None]) -> Tensor:
        values = [g for g in gradients if g is not None]
        norm = nn.utils.get_total_norm(values)
        if torch.isfinite(norm):
            return norm
        return cls._rescaled_norm(values)

    @classmethod
    @torch.no_grad()
    def clip(cls, parameters: Iterable[Tensor], limit: float) -> Tensor:
        """Clip in place once and return the pre-clip norm."""
        if not isfinite(limit) or limit < 0:
            raise ValueError("Gradient norm limit must be finite and non-negative.")
        parameters = list(parameters)
        gradients = [p.grad for p in parameters if p.grad is not None]
        norm = nn.utils.get_total_norm(gradients)
        # A scalar's norm can be finite even when its clip coefficient
        # underflows. Keep that case in scaled units, too.
        dtypes = {g.dtype for g in gradients} or {norm.dtype}
        smallest = max(torch.finfo(dtype).tiny for dtype in dtypes)
        if torch.isfinite(norm) & (norm <= limit / smallest):
            nn.utils.clip_grads_with_norm_(parameters, limit, norm)
            return norm
        return cls._rescaled_norm(gradients, limit)

    @classmethod
    def _rescaled_norm(
        cls, gradients: list[Tensor], limit: float | None = None
    ) -> Tensor:
        # A finite maximum distinguishes overflow in the reduction from a bad
        # element. Check the entire optimizer before modifying any gradients.
        values = [g for g in gradients if g.numel()]
        maximum = nn.utils.get_total_norm(values, norm_type=float("inf"))
        if not torch.isfinite(maximum):
            raise FloatingPointError(
                "Cannot clip gradients containing non-finite values."
            )

        # Normalize before squaring, even for FP64. Only one gradient at a
        # time needs wider arithmetic. A single tiny clip coefficient could
        # underflow in the original dtype or on devices flushing denormals.
        scale = maximum.to(torch.float32 if maximum.is_mps else torch.float64)
        squares = [
            cls._scaled(g, scale).abs().square().sum().to(scale.device) for g in values
        ]
        scaled_norm = torch.stack(squares).sum().sqrt()
        total = scale * scaled_norm
        if limit is not None and total + 1e-6 > limit:
            target = limit / (scaled_norm + 1e-6 / scale)
            for gradient in values:
                gradient.copy_(
                    cls._scaled(gradient, scale) * target.to(gradient.device)
                )
        return total

    @staticmethod
    def _scaled(gradient: Tensor, scale: Tensor) -> Tensor:
        dtype = scale.dtype
        if gradient.is_complex():
            dtype = torch.complex64 if scale.is_mps else torch.complex128
        return gradient.to(dtype) / scale.to(gradient.device)
