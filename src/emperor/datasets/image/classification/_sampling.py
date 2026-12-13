"""Global single-source and mixed batch schedules, sharded after each draw."""

import math
import random
from collections.abc import Iterator, Sequence
from itertools import islice, pairwise, zip_longest
from typing import Self, TypeVar

import torch
from torch.utils.data import BatchSampler, Dataset, DistributedSampler

from ._partition import ClassificationPartition

JointDraw = tuple[str, Sequence[int]]
_Draw = TypeVar("_Draw")


class _GlobalBatchSampler(DistributedSampler[_Draw]):
    """Lightning sets epochs on distributed samplers, including single-rank runs."""

    global_batch_size: int

    @classmethod
    def _distributed(
        cls, data: Dataset[object], batch_size: int, shuffle: bool, seed: int
    ) -> Self:
        distributed = torch.distributed.is_initialized()
        sampler = cls(
            data,
            num_replicas=torch.distributed.get_world_size() if distributed else 1,
            rank=torch.distributed.get_rank() if distributed else 0,
            shuffle=shuffle,
            seed=seed,
        )
        sampler.global_batch_size = batch_size
        return sampler


class JointBatchSampler(_GlobalBatchSampler[JointDraw]):
    """Draw uniformly among sources with remaining rows."""

    sizes: dict[str, int]

    @classmethod
    def for_sources(
        cls,
        data: Dataset[object],
        batch_size: int,
        shuffle: bool,
        seed: int,
        sizes: dict[str, int],
    ) -> Self:
        sampler = cls._distributed(data, batch_size, shuffle, seed)
        sampler.sizes = sizes
        return sampler

    def __len__(self) -> int:
        return sum(
            math.ceil(size / self.global_batch_size) for size in self.sizes.values()
        )

    def __iter__(self) -> Iterator[JointDraw]:
        rng = random.Random(self.seed + self.epoch)
        remaining: dict[str, Sequence[int]] = {}
        for name, size in self.sizes.items():
            if size:
                remaining[name] = (
                    rng.sample(range(size), size) if self.shuffle else range(size)
                )
        offsets = dict.fromkeys(remaining, 0)
        while remaining:
            name = (
                rng.choice(list(remaining)) if self.shuffle else next(iter(remaining))
            )
            start = offsets[name]
            end = min(start + self.global_batch_size, self.sizes[name])
            yield name, remaining[name][start + self.rank : end : self.num_replicas]
            offsets[name] = end
            if end == self.sizes[name]:
                del remaining[name]


class MixedBatchSampler(_GlobalBatchSampler[Sequence[int]]):
    """Shuffle all training rows together or cycle through evaluation sources."""

    cumulative_sizes: Sequence[int]

    @classmethod
    def for_sources(
        cls,
        data: Dataset[object],
        batch_size: int,
        shuffle: bool,
        seed: int,
        cumulative_sizes: Sequence[int],
    ) -> Self:
        sampler = cls._distributed(data, batch_size, shuffle, seed)
        sampler.cumulative_sizes = cumulative_sizes
        return sampler

    start_batch = 0

    def __len__(self) -> int:
        return math.ceil(self.cumulative_sizes[-1] / self.global_batch_size)

    def __iter__(self) -> Iterator[Sequence[int]]:
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = ClassificationPartition.random_indices(
                self.cumulative_sizes[-1], generator
            )
        else:
            indices = self.__evaluation_indices()
        batches = BatchSampler(indices, self.global_batch_size, drop_last=False)
        for batch in islice(batches, self.start_batch, None):
            yield batch[self.rank :: self.num_replicas]

    def __evaluation_indices(self) -> Iterator[int]:
        ranges = [
            range(start, end) for start, end in pairwise([0, *self.cumulative_sizes])
        ]
        for source_round in zip_longest(*ranges):
            yield from (index for index in source_round if index is not None)
