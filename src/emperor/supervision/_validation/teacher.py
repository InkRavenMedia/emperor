from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from torch import Tensor


class TeacherStateValidator:
    @staticmethod
    def validate_source(module: nn.Module | None, role: str) -> None:
        if not isinstance(module, nn.Module):
            raise ValueError(f"An EMA update requires the {role}.")

    @staticmethod
    def validate_finite(magnitudes: list[float], role: str) -> None:
        if not all(math.isfinite(value) for value in magnitudes):
            raise ValueError(
                f"EMA {role} requires finite parameters and teacher weights after the optimizer step."
            )

    @staticmethod
    def validate_layout(
        parameters: tuple[tuple[str, nn.Parameter], ...],
        names: tuple[str, ...],
        weights: tuple[Tensor, ...],
        role: str,
    ) -> None:
        if len(weights) != len(names) or tuple(name for name, _ in parameters) != names:
            raise ValueError(f"EMA {role} requires stable parameter names and order.")
        for (name, parameter), weight in zip(parameters, weights, strict=True):
            if parameter.shape != weight.shape:
                raise ValueError(
                    f"EMA {role}.{name} requires shape {tuple(weight.shape)}, got {tuple(parameter.shape)}."
                )
            if parameter.dtype != weight.dtype or weight.dtype not in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ):
                raise ValueError(
                    f"EMA {role}.{name} requires matching floating dtype, got {parameter.dtype} and {weight.dtype}."
                )
            if parameter.device != weight.device or weight.is_meta:
                raise ValueError(
                    f"EMA {role}.{name} requires a shared storage device, got {parameter.device} and {weight.device}."
                )
            if parameter.layout != torch.strided or weight.layout != torch.strided:
                raise ValueError(f"EMA {role}.{name} requires dense parameters.")
