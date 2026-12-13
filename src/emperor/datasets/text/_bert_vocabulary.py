from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

BERT_PAD_TOKEN = "[PAD]"
BERT_UNK_TOKEN = "[UNK]"
BERT_CLS_TOKEN = "[CLS]"
BERT_SEP_TOKEN = "[SEP]"
BERT_MASK_TOKEN = "[MASK]"

BERT_SPECIAL_TOKENS = [
    BERT_PAD_TOKEN,
    BERT_UNK_TOKEN,
    BERT_CLS_TOKEN,
    BERT_SEP_TOKEN,
    BERT_MASK_TOKEN,
]


@dataclass(frozen=True)
class BertSpecialTokenIds:
    pad: int
    unk: int
    cls: int
    sep: int
    mask: int

    @classmethod
    def from_vocabulary(
        cls,
        vocab: Mapping[str, int] | _IndexedVocabulary | _WordPieceVocabulary,
    ) -> BertSpecialTokenIds:
        if isinstance(vocab, _IndexedVocabulary):
            token_to_index = vocab.get_stoi()
        elif isinstance(vocab, _WordPieceVocabulary):
            token_to_index = vocab.get_vocab()
        else:
            token_to_index = vocab
        missing = [
            token for token in BERT_SPECIAL_TOKENS if token not in token_to_index
        ]
        if missing:
            raise KeyError(f"Missing BERT special tokens in vocabulary: {missing}")
        return cls(
            pad=int(token_to_index[BERT_PAD_TOKEN]),
            unk=int(token_to_index[BERT_UNK_TOKEN]),
            cls=int(token_to_index[BERT_CLS_TOKEN]),
            sep=int(token_to_index[BERT_SEP_TOKEN]),
            mask=int(token_to_index[BERT_MASK_TOKEN]),
        )

    def values(self) -> tuple[int, int, int, int, int]:
        return self.pad, self.unk, self.cls, self.sep, self.mask


@runtime_checkable
class _IndexedVocabulary(Protocol):
    @abstractmethod
    def get_stoi(self) -> Mapping[str, int]:
        """Map dataset tokens to their IDs."""


@runtime_checkable
class _WordPieceVocabulary(Protocol):
    @abstractmethod
    def get_vocab(self) -> Mapping[str, int]:
        """Map WordPiece strings to their IDs."""
