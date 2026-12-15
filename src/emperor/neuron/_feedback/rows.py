from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch
from torch import Tensor


@dataclass(frozen=True)
class FeedbackRows:
    valid: Tensor

    @cached_property
    def positions(self) -> Tensor:
        return self.valid.flatten().nonzero().flatten()

    @cached_property
    def by_length(self) -> list[tuple[int, Tensor]]:
        if (self.valid[:, 1:] & ~self.valid[:, :-1]).any():
            raise ValueError("Grouped feedback requires trailing padding.")
        lengths = self.valid.sum(dim=1)
        buckets: list[tuple[int, Tensor]] = []
        for value in lengths.bincount().nonzero().flatten().cpu().unbind():
            length = int(value)
            if length == 0:
                continue
            images = (lengths == length).nonzero()
            offsets = torch.arange(length, device=self.valid.device)
            positions = self.valid.size(1) * images + offsets
            buckets.append((length, positions))
        return buckets
