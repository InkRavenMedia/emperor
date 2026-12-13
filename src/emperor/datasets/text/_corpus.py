"""Read the pinned torchtext language-modeling sources once per adapter."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import cached_property
from importlib import import_module
from typing import Protocol


class _Example(Protocol):
    text: list[str]


class _Split(Protocol):
    examples: list[_Example]


class CorpusSource(Protocol):
    download: Callable[[str], str]
    splits: Callable[[object, str], Iterable[_Split]]


# The pinned torchtext package is untyped. Only its split reader and field
# constructor are needed, including its insertion of <eos> at line boundaries.
_datasets = import_module("torchtext.datasets")
PennTreebankSource: CorpusSource = _datasets.PennTreebank
WikiText2Source: CorpusSource = _datasets.WikiText2
WikiText103Source: CorpusSource = _datasets.WikiText103


class TextCorpus:
    def __init__(
        self, root: str, source: CorpusSource, tokenize: Callable[[str], list[str]]
    ) -> None:
        self.root = root
        self.source = source
        self.tokenize = tokenize

    def prepare(self) -> None:
        self.source.download(self.root)

    @cached_property
    def _splits(self) -> dict[str, _Split]:
        field = import_module("torchtext.data").Field(tokenize=self.tokenize)
        splits = self.source.splits(field, self.root)
        return dict(zip(("train", "valid", "test"), splits, strict=True))

    def tokens(self, split: str) -> Iterator[str]:
        for example in self._splits[split].examples:
            yield from example.text

    def lines(self, split: str) -> Iterator[str]:
        """Restore nonempty text units before training a WordPiece tokenizer."""
        for example in self._splits[split].examples:
            words: list[str] = []
            for token in example.text:
                if token != "<eos>":
                    words.append(token)
                elif words:
                    yield " ".join(words)
                    words.clear()
            if words:
                yield " ".join(words)
