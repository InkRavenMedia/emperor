from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Generic, TypeVar, cast

import torch
from torch.utils.data import DataLoader, Dataset

from emperor.datasets.image.classification._validation import MixedTrainLoaderValidator

from ._sampling import MixedBatchSampler

_IteratorMethod = TypeVar(
    "_IteratorMethod", bound=Callable[["MixedTrainLoader"], Iterator[object]]
)


@dataclass(frozen=True)
class _IteratorContract(Generic[_IteratorMethod]):
    base_method: _IteratorMethod

    def __call__(
        self,
        implementation: Callable[[MixedTrainLoader], Iterator[object]],
    ) -> _IteratorMethod:
        return cast(_IteratorMethod, implementation)


class MixedTrainLoader(DataLoader[object]):
    VALIDATOR = MixedTrainLoaderValidator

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
        self.VALIDATOR.validate_checkpoint_fields(state)
        epoch, delivered = state["epoch"], state["batches_delivered"]
        self.VALIDATOR.validate_checkpoint_progress(epoch, delivered, self)
        self._epoch = epoch
        self._delivered = delivered
        self._restoring = True
        self._schedule.set_epoch(epoch)

    @_IteratorContract(DataLoader[object].__iter__)
    def __iter__(self) -> Iterator[object]:
        epoch = self._schedule.epoch
        if not self._restoring or self._epoch != epoch:
            self._delivered = 0
        self._schedule.start_batch = self._delivered
        self._restoring = False
        self._epoch = epoch
        for batch in super().__iter__():
            self._delivered += 1
            yield batch
