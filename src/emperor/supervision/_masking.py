"""Mask complete positions without deleting them or changing their identities."""

from __future__ import annotations

import torch
from torch import Tensor

from emperor.supervision._options import MaskingOptions
from emperor.supervision._validation.batch import BatchValidator


class RepresentationMask:
    VALIDATOR = BatchValidator

    @classmethod
    def sample(
        cls,
        hidden: Tensor,
        valid: Tensor,
        option: MaskingOptions,
        ratio: float,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        cls.VALIDATOR.validate_tokens(hidden, valid)
        if option is MaskingOptions.FEATURES:
            return (
                torch.rand(hidden.shape, device=hidden.device, generator=generator)
                < ratio
            ) & valid.unsqueeze(-1)
        if hidden.size(1) == 0:
            return valid.unsqueeze(-1)
        lengths = valid.sum(1, keepdim=True)
        counts = (lengths * ratio).round().long()
        if 0 < ratio < 1:
            counts = counts.clamp_min(1).minimum((lengths - 1).clamp_min(0))
        if option is MaskingOptions.SPAN:
            # A span cannot cross a separator, even when both sentences share a batch row.
            positions = torch.arange(
                1, hidden.size(1) + 1, device=hidden.device
            ).expand_as(valid)
            run = positions - positions.masked_fill(valid, 0).cummax(1).values
            counts = counts.minimum(run.amax(1, keepdim=True))
            draw = torch.rand(valid.shape, device=hidden.device, generator=generator)
            end = draw.masked_fill(run < counts, -1).argmax(1, keepdim=True) + 1
            selected = valid & (positions <= end) & (positions > end - counts)
        else:
            scores = torch.rand(valid.shape, device=hidden.device, generator=generator)
            rank = scores.masked_fill(~valid, 2).argsort(1).argsort(1)
            selected = rank < counts
        return selected.unsqueeze(-1)

    @classmethod
    def reference(
        cls,
        student: Tensor,
        clean: Tensor | None,
        mask: Tensor | None,
        fraction: float,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        cls.VALIDATOR.validate_clean(clean, student)
        assert clean is not None
        if not fraction:
            return clean
        cls.VALIDATOR.validate_mask_shape(mask, clean)
        assert mask is not None
        # The reference can only hide a subset of the student's hidden positions.
        keep_mask = mask & (
            torch.rand(mask.shape, device=mask.device, generator=generator) < fraction
        )
        return torch.where(keep_mask, student, clean)
