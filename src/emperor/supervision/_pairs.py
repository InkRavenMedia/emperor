"""Sample within-example relationships without building pair or triplet grids."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.supervision._base import Scores
from emperor.supervision._losses import CosineMetric


@dataclass(frozen=True)
class PositionPairs:
    rows: Tensor
    first: Tensor
    second: Tensor
    third: Tensor | None = None

    @classmethod
    def unordered(
        cls, valid: Tensor, limit: int, *, anchors: Tensor | None = None
    ) -> PositionPairs:
        """Two distinct valid positions with at least one selected endpoint."""
        count = valid.sum(dim=1)
        total = count * (count - 1) // 2
        if anchors is None:
            positions = valid.nonzero()[:, 1]
            rows, ordinal = cls.__sample(total, limit)
        else:
            # Place the unselected positions first and skip the triangle of
            # pairs between them. Each remaining pair then occurs exactly once.
            unselected = valid & ~anchors
            size = unselected.sum(dim=1)
            skipped = size * (size - 1) // 2
            rows, ordinal = cls.__sample(total - skipped, limit)
            ordinal = ordinal + skipped[rows]
            ordered = torch.cat((unselected, anchors), dim=1)
            positions = ordered.nonzero()[:, 1] % max(1, valid.size(1))
        first, second = cls.__triangle(ordinal)
        start = (count.cumsum(0) - count)[rows]
        return cls(rows, positions[start + first], positions[start + second])

    @classmethod
    def angles(cls, anchors: Tensor, valid: Tensor, limit: int) -> PositionPairs:
        """A selected anchor and two distinct valid neighbors."""
        count = valid.sum(dim=1)
        neighbors = (count - 1).clamp_min(0)
        per_anchor = neighbors * (neighbors - 1) // 2
        selected = anchors.sum(dim=1)
        rows, ordinal = cls.__sample(selected * per_anchor, limit)
        anchor_rank = ordinal // per_anchor[rows]
        neighbor_rank = ordinal % per_anchor[rows]
        start = (selected.cumsum(0) - selected)[rows]
        first = anchors.nonzero()[:, 1][start + anchor_rank]

        # Skip the anchor when decoding neighbors from the compact valid list.
        skipped = valid.cumsum(dim=1)[rows, first] - 1
        start = (count.cumsum(0) - count)[rows]
        positions = valid.nonzero()[:, 1]
        neighbor_rank, other = cls.__triangle(neighbor_rank)
        third = positions[start + other + (other >= skipped)]
        second = positions[start + neighbor_rank + (neighbor_rank >= skipped)]
        return cls(rows, first, second, third)

    @staticmethod
    def __sample(counts: Tensor, limit: int) -> tuple[Tensor, Tensor]:
        # One ordinal per equal-width interval. Small groups use all entries.
        sizes = counts.clamp_max(limit)
        rows = torch.arange(sizes.numel(), device=sizes.device).repeat_interleave(sizes)
        offsets = (
            torch.arange(rows.numel(), device=rows.device)
            - (sizes.cumsum(0) - sizes)[rows]
        )
        ordinals = ((2 * offsets + 1) * counts[rows]) // (2 * sizes[rows])
        return rows, ordinals

    @staticmethod
    def __triangle(ordinal: Tensor) -> tuple[Tensor, Tensor]:
        # Row i of the lower triangle starts at i*(i-1)/2.
        # MPS lacks float64. Correct the approximate square root against
        # exact integer boundaries even when the ordinal exceeds 2**24.
        first = ((ordinal.float() * 2 + 0.25).sqrt() + 0.5).long()
        first = first - (first * (first - 1) // 2 > ordinal).long()
        first = first + (first * (first + 1) // 2 <= ordinal).long()
        second = ordinal - first * (first - 1) // 2
        return first, second

    def cosine(self, vectors: Tensor) -> Tensor:
        first = vectors[self.rows, self.first].float()
        second = vectors[self.rows, self.second].float()
        return CosineMetric.similarity(first, second)

    def support(self, weights: Tensor) -> Tensor:
        selected = weights[self.rows, self.first].float()
        if self.third is None:
            selected = selected + weights[self.rows, self.second].float()
        return selected

    def weighted(self, values: Tensor, weights: Tensor, batch_size: int) -> Scores:
        zeros = values.new_zeros(batch_size)
        weights = weights.to(values.dtype)
        total = zeros.scatter_add(0, self.rows, weights)
        summed = zeros.scatter_add(0, self.rows, weights * values)
        return Scores(summed / total.masked_fill(total == 0, 1), total > 0)
