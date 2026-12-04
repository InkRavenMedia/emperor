from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.sampler._selection.losses import SwitchLoss

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate


class NeuronRoutingBalance(SwitchLoss):
    """Pool Switch statistics from one forward in the live grid's coordinate space."""

    def __init__(
        self, owner: NeuronCluster, topology: ClusterTopologyDelegate, weight: float
    ) -> None:
        super().__init__(len(owner.cluster), weight)
        grid = owner.entry_coordinates
        self.extent = grid.new_tensor(
            (
                owner.x_axis_total_neurons,
                owner.y_axis_total_neurons,
                owner.z_axis_total_neurons,
            )
        )
        self.strides = grid.new_tensor(
            (
                owner.y_axis_total_neurons * owner.z_axis_total_neurons,
                owner.z_axis_total_neurons,
                1,
            )
        )
        cells = grid.new_tensor(
            [topology.parse_neuron_name(name) for name in owner.cluster]
        )
        self.live_ids = ((cells - 1) * self.strides).sum(dim=-1).sort().values

    def _destination_indices(self, coordinates: Tensor) -> Tensor:
        # A compact histogram also works for partially occupied and growing grids.
        ids = ((coordinates - 1) * self.strides).sum(dim=-1)
        count = self.live_ids.numel()
        positions = torch.searchsorted(self.live_ids, ids).clamp_max(count - 1)
        in_bounds = ((coordinates >= 1) & (coordinates <= self.extent)).all(dim=-1)
        return torch.where(
            in_bounds & (self.live_ids[positions] == ids), positions, count
        )

    def observe(self, logits: Tensor, candidates: Tensor, selected: Tensor) -> None:
        count = self.live_ids.numel()
        candidate_ids = self._destination_indices(candidates)
        selected_ids = self._destination_indices(selected)
        valid_selections = (selected_ids < count).sum(dim=-1, keepdim=True)

        # Score only live destinations. An all-escape selection contributes zero.
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        invalid = candidate_ids == count
        # When every candidate is an exit, keep softmax finite before zeroing it.
        masked_logits = logits.masked_fill(invalid & ~invalid.all(), -torch.inf)
        probabilities = masked_logits.softmax(dim=-1).masked_fill(invalid, 0)
        probability_mass = (probabilities * valid_selections).sum(dim=0)

        # The last bin discards exits for both the soft and hard statistics.
        bins = logits.new_zeros(count + 1)
        mass = bins.index_add(0, candidate_ids, probability_mass)
        assignments = selected_ids.flatten()
        visits = bins.index_add(0, assignments, bins.new_ones(assignments.shape))
        self.accumulate_totals(mass[:count], visits[:count])
