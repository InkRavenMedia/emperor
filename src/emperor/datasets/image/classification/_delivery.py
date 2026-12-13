"""Track the batches actually delivered to Lightning, independent of prefetch."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TypeVar, cast

import torch
from torch.utils.data import DataLoader, Dataset

from ._sampling import MixedBatchSampler

_IteratorMethod = TypeVar(
    "_IteratorMethod", bound=Callable[["MixedTrainLoader"], Iterator[object]]
)


def _iterator_contract(
    method: _IteratorMethod,
) -> Callable[[Callable[[MixedTrainLoader], Iterator[object]]], _IteratorMethod]:
    # PyTorch annotates __iter__ with a private concrete type. Preserve its method
    # signature while implementing only the public Python iterator contract.
    def adapt(
        implementation: Callable[[MixedTrainLoader], Iterator[object]],
    ) -> _IteratorMethod:
        return cast(_IteratorMethod, implementation)

    return adapt


class MixedTrainLoader(DataLoader[object]):
    _epoch = 0
    _delivered = 0
    _restoring = False
    _schedule: MixedBatchSampler

    @classmethod
    def for_training(
        cls,
        dataset: Dataset[object],
        sampler: MixedBatchSampler,
        num_workers: int,
        generator: torch.Generator | None,
    ) -> MixedTrainLoader:
        loader = cls(
            dataset,
            batch_size=None,
            sampler=sampler,
            num_workers=num_workers,
            generator=generator,
        )
        loader._schedule = sampler
        return loader

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self._epoch, "batches_delivered": self._delivered}

    def load_state_dict(self, state: dict[str, int]) -> None:
        if state.keys() != {"epoch", "batches_delivered"}:
            raise ValueError(
                "A mixed loader checkpoint requires epoch and batches_delivered."
            )
        epoch, delivered = state["epoch"], state["batches_delivered"]
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Mixed loader epoch must be a nonnegative integer.")
        if type(delivered) is not int or not 0 <= delivered <= len(self):
            raise ValueError(
                "Mixed loader batches_delivered exceeds the current schedule."
            )
        self._epoch = epoch
        self._delivered = delivered
        self._restoring = True
        self._schedule.set_epoch(epoch)

    @_iterator_contract(DataLoader[object].__iter__)
    def __iter__(self) -> Iterator[object]:
        # Lightning restores the sampler epoch after constructing its first iterator.
        # Delay worker creation until the first request sees the restored state.
        epoch = self._schedule.epoch
        if not self._restoring or self._epoch != epoch:
            self._delivered = 0
        self._schedule.start_batch = self._delivered
        self._restoring = False
        self._epoch = epoch
        for batch in super().__iter__():
            self._delivered += 1
            yield batch
