from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LocalGroups:
    """Consecutive, nonempty intervals starting at ceil(i * length / slots)."""

    membership: Tensor
    starts: Tensor
    sizes: Tensor

    @classmethod
    def for_tokens(
        cls, tokens: Tensor, slot_budget: int, group_size: int | None
    ) -> LocalGroups:
        length = tokens.size(1)
        positions = torch.arange(length, device=tokens.device)
        if group_size is not None:
            starts = torch.arange(0, length, group_size, device=tokens.device)
            sizes = (length - starts).clamp_max(group_size)
            return cls(positions // group_size, starts, sizes)
        slots = min(length, slot_budget)
        edges = torch.arange(slots + 1, device=tokens.device)
        boundaries = (edges * length + slots - 1) // slots
        return cls(positions * slots // length, boundaries[:-1], boundaries.diff())

    def pack(self, tokens: Tensor, width: int) -> tuple[Tensor, Tensor]:
        """Pad short groups on the right, returning the exact inverse index map."""
        batch, length, features = tokens.shape
        count = self.sizes.numel()
        positions = torch.arange(length, device=tokens.device)
        if length == count * width:
            return tokens.reshape(batch, count, width, features), positions
        offsets = positions - self.starts.index_select(0, self.membership)
        overflow = length > count * width
        if overflow:
            # Only implicit widths can overflow. Subdivide long groups into
            # balanced contiguous bins. Average each bin and reuse its expanded
            # value at every original member, so every position contributes.
            offsets = offsets * width // self.sizes.index_select(0, self.membership)
        indices = self.membership * width + offsets
        if overflow:
            packed = self.reduce(tokens, indices, count * width, "mean")
        else:
            packed = tokens.new_zeros(batch, count * width, features)
            packed.index_copy_(1, indices, tokens)
        return packed.view(batch, count, width, features), indices

    @staticmethod
    def reduce(tokens: Tensor, indices: Tensor, count: int, reduction: str) -> Tensor:
        # Half-precision sums can overflow even with representable group means.
        dtype = torch.promote_types(tokens.dtype, torch.float32)
        values = tokens.to(dtype)
        pooled = values.new_full(
            (tokens.size(0), count, tokens.size(2)),
            -torch.inf if reduction == "amax" else 0,
        )
        pooled.scatter_reduce_(
            1,
            indices[None, :, None].expand_as(values),
            values,
            reduce=reduction,
            include_self=False,
        )
        # ScatterReduceBackward saves the pooled values. The block may update
        # its compact input in-place, so give it independent storage.
        return pooled.to(tokens.dtype, copy=pooled.requires_grad)

    def interpolate(self, slots: Tensor) -> Tensor:
        """Linearly interpolate the nearest group centers, clamping the ends."""
        dtype = torch.promote_types(slots.dtype, torch.float32)
        centers = self.starts.to(dtype) + (self.sizes.to(dtype) - 1) / 2
        positions = torch.arange(
            self.membership.numel(), device=slots.device, dtype=dtype
        )
        # Each token lies between its own center and at most one neighbor.
        before = positions < centers.index_select(0, self.membership)
        left = torch.where(before, self.membership - 1, self.membership)
        left = left.clamp(0, slots.size(1) - 2)
        start = centers.index_select(0, left)
        end = centers.index_select(0, left + 1)
        weight = ((positions - start) / (end - start)).clamp(0, 1)
        values = slots.to(dtype)
        return torch.lerp(
            values.index_select(1, left),
            values.index_select(1, left + 1),
            weight[None, :, None],
        ).to(slots.dtype)
