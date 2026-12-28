"""Translate task-owned spatial targets into the encoder's patch grid."""

from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from emperor.supervision import SupervisionBatch


class _Geometry(Protocol):
    @property
    def patch_size(self) -> int: ...

    @property
    def stride(self) -> int: ...

    @property
    def padding(self) -> int: ...

    @property
    def prefix_tokens(self) -> int: ...


class PatchTargets:
    def __init__(self, geometry: _Geometry, mask: Tensor) -> None:
        self.geometry = geometry
        self.mask = mask
        self.masked = self._sum(mask.float())

    def _sum(self, values: Tensor) -> Tensor:
        geometry = self.geometry
        patches = F.unfold(
            values,
            geometry.patch_size,
            padding=geometry.padding,
            stride=geometry.stride,
        )
        return F.pad(patches.sum(1), (geometry.prefix_tokens, 0))

    def batch(self, ratio: float, labels: Tensor | None = None) -> SupervisionBatch:
        coverage = self._sum(torch.ones_like(self.mask, dtype=torch.float32))
        return SupervisionBatch(
            support=self.masked / coverage.clamp_min(1),
            valid=coverage > 0,
            labels=labels,
            input_mask=self.mask,
            token_module="patch",
            mask_ratio=ratio,
        )

    def errors(self, prediction: Tensor, images: Tensor) -> Tensor:
        error = (
            (prediction.detach().float() - images.detach().float())
            .abs()
            .mean(1, keepdim=True)
        )
        return self._sum(error * self.mask) / self.masked.clamp_min(1)
