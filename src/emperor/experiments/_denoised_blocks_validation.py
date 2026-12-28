from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


class DenoisedBlocksObjectiveValidator:
    @staticmethod
    def validate_fraction(noise_fraction: float) -> None:
        if (
            isinstance(noise_fraction, bool)
            or not isinstance(noise_fraction, Real)
            or not 0 <= noise_fraction <= 1
        ):
            raise ValueError("noise_fraction must be a finite number in [0,1].")

    @classmethod
    def validate_interpolation(
        cls, clean: object, noise: object, noise_fraction: float
    ) -> None:
        import torch

        cls.validate_fraction(noise_fraction)
        if (
            not isinstance(clean, torch.Tensor)
            or not isinstance(noise, torch.Tensor)
            or not clean.is_floating_point()
            or noise.shape != clean.shape
            or noise.device != clean.device
            or noise.dtype != clean.dtype
        ):
            raise ValueError(
                "Clean codes and noise must use the same floating layout, dtype and device."
            )
        if not torch.isfinite(clean).all() or not torch.isfinite(noise).all():
            raise ValueError("Flow targets and noise must be finite.")

    @classmethod
    def validate_request(
        cls,
        prompt: Tensor,
        padding: Tensor,
        targets: object,
        *,
        width: int,
        slots: int,
        maximum: int,
        noise_fraction: float,
        reconstruction_weight: float,
        kl_weight: float,
    ) -> None:
        import torch

        cls.validate_fraction(noise_fraction)
        for parameter in (reconstruction_weight, kl_weight):
            if (
                isinstance(parameter, bool)
                or not isinstance(parameter, Real)
                or not math.isfinite(parameter)
                or parameter < 0
            ):
                raise ValueError(
                    "Reconstruction and KL loss weights must be finite and nonnegative."
                )
        if (
            not isinstance(targets, torch.Tensor)
            or targets.ndim != 4
            or targets.size(0) != prompt.size(0)
            or targets.shape[2:] != (slots, width)
            or not 1 <= targets.size(1) <= maximum
            or targets.device != prompt.device
            or targets.dtype != prompt.dtype
        ):
            raise ValueError(
                "Clean blocks must match [batch, blocks, slots, features], the prompt dtype and device, and max_steps."
            )
        if padding.all(1).any() or not targets.isfinite().all():
            raise ValueError(
                "Supervised blocks require finite targets and a visible prompt in every example."
            )
