import math
from contextlib import nullcontext
from typing import Any, cast

import torch
from torch import Tensor

from emperor.experts._config import SparseTopKMixtureOfExpertsConfig
from emperor.experts._options import DroppedTokenOptions


class ExpertCapacityHandler:
    def __init__(self, cfg: SparseTopKMixtureOfExpertsConfig) -> None:
        self.capacity_factor = cast(float, cfg.capacity_factor)
        self.num_experts = cast(int, cfg.num_experts)
        self.top_k = cast(int, cfg.top_k)
        self.dropped_token_behavior = (
            cfg.dropped_token_behavior or DroppedTokenOptions.ZEROS
        )

    def split(
        self, positions: Tensor, batch_size: int, *, training: bool
    ) -> tuple[Tensor, Tensor]:
        if self.capacity_factor == 0:
            return positions, positions[:0]

        from emperor.supervision import SupervisionContext

        scope = SupervisionContext.current()
        groups = scope.row_groups(batch_size) if scope is not None else None
        if groups is not None and positions.numel():
            owners = groups[positions // self.top_k]
            active: list[Tensor] = []
            overflow: list[Tensor] = []
            # Preserve the task's permutation even when other groups overflow.
            for group in sorted(cast(Any, owners).unique().tolist(), reverse=True):
                with (
                    SupervisionContext.isolated_rng(positions.device)
                    if group
                    else nullcontext()
                ):
                    kept, dropped = self._split(
                        positions[owners == group],
                        int((groups == group).sum()),
                        training,
                    )
                active.append(kept)
                overflow.append(dropped)
            return torch.cat(active[::-1]), torch.cat(overflow[::-1])
        return self._split(positions, batch_size, training)

    def _split(
        self, positions: Tensor, batch_size: int, training: bool
    ) -> tuple[Tensor, Tensor]:
        count = positions.numel()
        capacity = self.__capacity(batch_size, count)
        if count <= capacity:
            return positions, positions[:0]

        if training:
            permutation = torch.randperm(count, device=positions.device)
            positions = positions[permutation]
        return positions[:capacity], positions[capacity:]

    def __capacity(self, batch_size: int, count: int) -> int:
        total_assignments = batch_size * self.top_k
        if self.capacity_factor >= count * self.num_experts / max(1, total_assignments):
            return count
        mean_assignments = total_assignments / self.num_experts
        return max(1, math.ceil(mean_assignments * self.capacity_factor))

    def dropped_samples(self, input_batch: Tensor, token_indices: Tensor) -> Tensor:
        if self.dropped_token_behavior == DroppedTokenOptions.IDENTITY:
            return input_batch[token_indices]
        return input_batch.new_zeros((token_indices.numel(), input_batch.size(-1)))
