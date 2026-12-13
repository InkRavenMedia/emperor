"""Typed boundary for Hugging Face's single, non-streaming split loader."""

from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

_Row = TypeVar("_Row")


if TYPE_CHECKING:
    _RowCo = TypeVar("_RowCo", covariant=True)

    class _LoadDataset(Protocol[_RowCo]):
        def __call__(
            self,
            name: str,
            /,
            *subsets: str,
            split: str,
            cache_dir: str | None = None,
        ) -> Sequence[_RowCo]: ...


class RowProvider(Generic[_Row]):
    """Keep the provider lazy and its expected row schema with the adapter."""

    def __init__(self, name: str, *subsets: str) -> None:
        self._name = name
        self._subsets = subsets

    def load(self, split: str, *, cache_dir: str | None = None) -> Sequence[_Row]:
        load_dataset: _LoadDataset[_Row] = import_module("datasets").load_dataset
        if cache_dir is None:
            return load_dataset(self._name, *self._subsets, split=split)
        return load_dataset(
            self._name, *self._subsets, split=split, cache_dir=cache_dir
        )
