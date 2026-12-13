"""Operations used from the partially typed tokenizers Python bindings."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Protocol

    from tokenizers.decoders import WordPiece as WordPieceDecoder
    from tokenizers.models import WordPiece
    from tokenizers.normalizers import BertNormalizer
    from tokenizers.pre_tokenizers import BertPreTokenizer
    from tokenizers.trainers import WordPieceTrainer

    class _Encoding(Protocol):
        @property
        def ids(self) -> list[int]: ...

    class WordPieceEncoder(Protocol):
        def encode(self, text: str) -> _Encoding: ...

    class WordPieceTokenizer(Protocol):
        normalizer: BertNormalizer
        pre_tokenizer: BertPreTokenizer
        decoder: WordPieceDecoder

        def encode(self, text: str) -> _Encoding: ...
        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str: ...
        def id_to_token(self, index: int) -> str | None: ...
        def token_to_id(self, token: str) -> int | None: ...
        def get_vocab(self) -> dict[str, int]: ...
        def get_vocab_size(self, with_added_tokens: bool = True) -> int: ...
        def add_special_tokens(self, tokens: list[str]) -> int: ...
        def train_from_iterator(
            self, rows: Iterable[str], *, trainer: WordPieceTrainer
        ) -> None: ...
        def save(self, path: str) -> None: ...

    class _Factory(Protocol):
        def __call__(self, model: WordPiece) -> WordPieceTokenizer: ...
        def from_file(self, path: str) -> WordPieceTokenizer: ...

    class Normalizer(Protocol):
        def normalize_str(self, text: str, /) -> str: ...

    class PreTokenizer(Protocol):
        def pre_tokenize_str(
            self, text: str, /
        ) -> list[tuple[str, tuple[int, int]]]: ...


Tokenizer: _Factory = import_module("tokenizers").Tokenizer
