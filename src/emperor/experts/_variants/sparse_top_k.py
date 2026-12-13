"""Sparse token dispatch, capacity limiting and assignment reconstruction."""

from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.experts._config import SparseTopKMixtureOfExpertsConfig
from emperor.experts._routing.capacity import ExpertCapacityHandler
from emperor.experts._token import TokenExperts, TokenMixtureOfExperts
from emperor.experts._validation.sparse_top_k import SparseTopKMixtureOfExpertsValidator


@dataclass(frozen=True)
class _ExpertBatch:
    expert_index: int
    positions: Tensor
    samples: Tensor


class SparseTopKExperts(TokenExperts):
    def __init__(self, cfg: SparseTopKMixtureOfExpertsConfig) -> None:
        super().__init__(cfg)
        self.capacity = ExpertCapacityHandler(cfg)

    def forward(
        self, input_batch: Tensor, probabilities: Tensor, indices: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        # Resolve all capacity draws before a stochastic expert can consume RNG.
        assignments = self.__positions_by_expert(indices)
        retained: list[_ExpertBatch] = []
        dropped: list[_ExpertBatch] = []
        for expert_index, positions in assignments:
            active, overflow = self.capacity.split(
                positions, input_batch.size(0), training=self.training
            )
            # One token owns consecutive positions in the flattened [tokens, k] layout.
            samples = input_batch[active // self.top_k]
            retained.append(_ExpertBatch(expert_index, active, samples))
            if overflow.numel():
                fallback = self.capacity.dropped_samples(
                    input_batch, overflow // self.top_k
                )
                dropped.append(_ExpertBatch(expert_index, overflow, fallback))

        return self.__evaluate(retained, dropped, probabilities)

    def forward_assignments(
        self, input_batch: Tensor, probabilities: Tensor, indices: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Reduce already-expanded rows. Capacity was resolved at token dispatch."""
        batches = [
            _ExpertBatch(expert_index, positions, input_batch[positions])
            for expert_index, positions in self.__positions_by_expert(indices)
        ]
        return self.__evaluate(batches, [], probabilities)

    def __positions_by_expert(self, indices: Tensor | None) -> list[tuple[int, Tensor]]:
        if indices is None:
            raise ValueError("Sparse routing requires expert indices.")
        # Scalar comparisons wrap for narrow IDs when the bank exceeds their range.
        expert_ids = indices.flatten().long()
        assignments: list[tuple[int, Tensor]] = []
        for expert_index in range(self.num_experts):
            positions = (expert_ids == expert_index).nonzero().flatten()
            if positions.numel():
                assignments.append((expert_index, positions))
        return assignments

    def __evaluate(
        self,
        retained: list[_ExpertBatch],
        dropped: list[_ExpertBatch],
        probabilities: Tensor,
    ) -> tuple[Tensor, Tensor]:
        weights = probabilities.flatten() if self.weighting.before else None
        total_loss = retained[0].samples.new_zeros(())
        outputs: list[Tensor] = []
        for batch in retained:
            samples = self.__weighted_inputs(batch, weights)
            expert_output, expert_loss = self._run_expert(batch.expert_index, samples)
            outputs.append(expert_output)
            total_loss = total_loss + expert_loss
        outputs.extend(self.__weighted_inputs(batch, weights) for batch in dropped)

        # Each position occurs exactly once, including assignments handled by fallback.
        positions = torch.cat([batch.positions for batch in retained + dropped])
        expert_rows = torch.cat(outputs, dim=0)
        sample_rows = torch.empty_like(expert_rows)
        sample_rows.index_copy_(0, positions, expert_rows)
        return sample_rows, total_loss

    def __weighted_inputs(self, batch: _ExpertBatch, weights: Tensor | None) -> Tensor:
        if weights is None:
            return batch.samples
        return self.weighting.apply_before(batch.samples, weights[batch.positions])


class SparseTopKMixtureOfExperts(TokenMixtureOfExperts):
    VALIDATOR = SparseTopKMixtureOfExpertsValidator
    EXPERTS = SparseTopKExperts
