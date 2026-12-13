"""Word IDs for adapters that use the pinned torchtext vocabulary ordering."""

from abc import abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib import import_module
from typing import Protocol

import torch

Tokenizer = Callable[[str], list[str]]


class _WordIndex(Protocol):
    itos: list[str]


class _VocabFactory(Protocol):
    @abstractmethod
    def __call__(
        self, counts: Counter[str], *, max_size: int | None, specials: list[str]
    ) -> _WordIndex:
        """Order the counted words after the reserved tokens."""


class Vocabulary:
    """Keep unknown lookup independent of torchtext's hardcoded <unk> spelling."""

    def __init__(self, tokens: Sequence[str], unknown_token: str) -> None:
        self._tokens = tuple(tokens)
        self._indices = {token: index for index, token in enumerate(tokens)}
        self._unknown_index = self._indices[unknown_token]

    @staticmethod
    def basic_english_tokenizer() -> Tokenizer:
        return import_module("torchtext.data.utils").get_tokenizer("basic_english")

    @classmethod
    def from_tokens(
        cls,
        token_sequences: Iterable[Iterable[str]],
        *,
        specials: Sequence[str],
        max_tokens: int | None = None,
        unknown_token: str = "<unk>",
    ) -> "Vocabulary":
        """Count once. The public cap includes specials, torchtext's max_size excludes them."""
        if unknown_token not in specials or len(set(specials)) != len(specials):
            raise ValueError(
                "Special tokens must be unique and include the unknown token."
            )
        if max_tokens is not None and max_tokens < len(specials):
            raise ValueError("max_tokens must accommodate every special token.")
        counts: Counter[str] = Counter()
        for tokens in token_sequences:
            counts.update(tokens)
        factory: _VocabFactory = import_module("torchtext.vocab").Vocab
        index = factory(
            counts,
            specials=list(specials),
            max_size=None if max_tokens is None else max_tokens - len(specials),
        )
        return cls(index.itos, unknown_token)

    def __len__(self) -> int:
        return len(self._tokens)

    def __getitem__(self, token: str) -> int:
        return self._indices.get(token, self._unknown_index)

    def __call__(self, tokens: Iterable[str]) -> list[int]:
        return [self[token] for token in tokens]

    def lookup_token(self, index: int) -> str:
        return self._tokens[index]

    def get_stoi(self) -> Mapping[str, int]:
        return self._indices.copy()

    def encode_text(self, text: str, tokenizer: Tokenizer, length: int) -> torch.Tensor:
        tokens = self(tokenizer(text)[:length])
        padding = [self["<pad>"]] * (length - len(tokens))
        return torch.tensor(tokens + padding, dtype=torch.long)
