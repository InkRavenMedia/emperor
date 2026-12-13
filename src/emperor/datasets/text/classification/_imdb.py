from collections.abc import Iterable, Iterator
from importlib import import_module
from pathlib import Path
from typing import Protocol

from emperor.datasets.text.classification._adapter import ClassificationAdapter

_LABEL_MAP = {"pos": 1, "neg": 0}


class _Review(Protocol):
    text: str
    label: str


class IMDB(ClassificationAdapter):
    vocab_size: int = 101521  # approximate IMDB vocab size with basic_english tokenizer
    num_classes: int = 2
    flattened_input_dim: int = vocab_size
    sequence_length: int = 256

    _labels = ("negative", "positive")

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 256,
    ) -> None:
        super().__init__(batch_size, sequence_length)

    def _acquire(self) -> Path:
        return Path(import_module("torchtext.datasets").IMDB.download(self.root))

    def _rows(self, source: Path, split: str) -> Iterator[tuple[int, str]]:
        raw_field = import_module("torchtext.data").RawField
        reviews: Iterable[_Review] = import_module("torchtext.datasets").IMDB(
            str(source / split), raw_field(), raw_field()
        )
        for review in reviews:
            yield _LABEL_MAP[review.label], review.text
