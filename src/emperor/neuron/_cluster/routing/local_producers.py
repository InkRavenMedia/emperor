from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.neuron._learning.batch import LocalLearningBatch

from .state import IndexRows

if TYPE_CHECKING:
    from .local_round import LocalRound


class LocalProducers:
    def __init__(self, rows: Tensor) -> None:
        self.outputs: list[Tensor] = []
        self.supervised = LocalLearningBatch.exit_supervision()
        self.counts: list[int] = []
        self.locations = rows.new_full((rows.size(0), 2), -1)
        self.coordinates = rows.new_zeros((rows.size(0), 3))
        self.rounds = torch.zeros_like(rows)

    def record(self, current: LocalRound, selected: Tensor, rows: Tensor) -> None:
        real = current.valid[rows, selected]
        self.coordinates = torch.where(
            real[:, None], current.coordinates[rows, selected], self.coordinates
        )
        self.rounds = self.rounds.masked_fill(real, current.number)
        # A sampler may route several slots of one row to the same receiver.
        # Record each slot once, then retain only the selected real producer.
        locations = rows.new_zeros((*current.valid.shape, 2))
        for branch in current.branches:
            locations[branch.rows, branch.slots, 0] = len(self.outputs)
            locations[branch.rows, branch.slots, 1] = torch.arange(
                branch.rows.size(0), device=rows.device
            )
            self.outputs.append(branch.tokens.hidden)
        self.locations = torch.where(
            real[:, None], locations[rows, selected], self.locations
        )
        self.__retain_producers()

    def __retain_producers(self) -> None:
        groups = self.locations[:, 0]
        sizes = groups.new_zeros(len(self.outputs))
        sizes.scatter_add_(0, groups, torch.ones_like(groups))
        if self.supervised is None:
            counts = labeled_counts = cast(IndexRows[list[int]], sizes).tolist()
        else:
            eligible = torch.zeros_like(sizes)
            eligible.scatter_add_(0, groups, self.supervised.long())
            counts, labeled_counts = cast(
                IndexRows[list[list[int]]], torch.stack((sizes, eligible))
            ).tolist()
        retained: list[Tensor] = []
        self.counts.clear()
        for output, count, labeled in zip(
            self.outputs, counts, labeled_counts, strict=True
        ):
            if count:
                retained.append(output if labeled else output.detach())
                self.counts.append(count)
        if len(retained) != len(self.outputs):
            compact = sizes.ne(0).long().cumsum(0) - 1
            self.locations[:, 0] = compact[groups]
        self.outputs = retained

    def gather(self) -> Tensor:
        groups, offsets = self.locations.unbind(1)
        ordered = groups.argsort()
        destinations = torch.split(ordered, self.counts)
        parts = [
            output.index_select(0, offsets[indices])
            for output, indices in zip(self.outputs, destinations, strict=True)
        ]
        self.outputs.clear()
        return torch.cat(parts).index_select(0, ordered.argsort())
