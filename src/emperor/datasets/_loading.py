"""Loader policy for ordinary map-style datasets with default collation."""

from typing import TypeVar

import torch
from torch.utils.data import DataLoader, Dataset

_Sample = TypeVar("_Sample")


def standard_loader(
    data: Dataset[_Sample],
    *,
    batch_size: int,
    num_workers: int,
    train: bool,
    seed: int | None = None,
    drop_last: bool | None = None,
) -> DataLoader[_Sample]:
    """Shuffle training rows and retain all evaluation rows by default."""
    generator = (
        torch.Generator().manual_seed(seed) if train and seed is not None else None
    )
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=train and bool(data),
        num_workers=num_workers,
        drop_last=train if drop_last is None else drop_last,
        generator=generator,
    )
