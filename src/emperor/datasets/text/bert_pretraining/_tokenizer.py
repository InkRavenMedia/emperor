from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING

from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.trainers import WordPieceTrainer

from emperor.datasets.text._bert_vocabulary import (
    BERT_SPECIAL_TOKENS,
    BERT_UNK_TOKEN,
)
from emperor.datasets.text._wordpiece import Tokenizer

if TYPE_CHECKING:
    from emperor.datasets.text._wordpiece import (
        Normalizer,
        PreTokenizer,
        WordPieceTokenizer,
    )

BERT_PRETRAINING_TARGET_VOCAB_SIZE = 30522


@dataclass(frozen=True)
class BertWordPieceTrainer:
    """Count and encode with the same BERT normalization and word boundaries."""

    vocab_size: int = BERT_PRETRAINING_TARGET_VOCAB_SIZE

    def train(self, text_units: Iterable[str]) -> WordPieceTokenizer:
        normalizer = BertNormalizer(lowercase=True)
        pre_tokenizer = BertPreTokenizer()
        counts = self.__word_counts(text_units, normalizer, pre_tokenizer)
        vocabulary = self.__train_vocabulary(counts)

        tokenizer = Tokenizer(WordPiece(vocab=vocabulary, unk_token=BERT_UNK_TOKEN))
        tokenizer.normalizer = normalizer
        tokenizer.pre_tokenizer = pre_tokenizer
        tokenizer.add_special_tokens(BERT_SPECIAL_TOKENS)
        return tokenizer

    @staticmethod
    def normalise_text_units(text_units: Iterable[str]) -> Iterator[str]:
        for unit in text_units:
            unit = str(unit).strip()
            if unit:
                yield unit

    @classmethod
    def __word_counts(
        cls,
        text_units: Iterable[str],
        normalizer: Normalizer,
        pre_tokenizer: PreTokenizer,
    ) -> Counter[str]:
        units = cls.normalise_text_units(text_units)
        counts: Counter[str] = Counter()
        for unit in chain((next(units, BERT_UNK_TOKEN),), units):
            text = normalizer.normalize_str(unit)
            counts.update(word for word, _ in pre_tokenizer.pre_tokenize_str(text))
        return counts

    def __train_vocabulary(self, counts: Counter[str]) -> dict[str, int]:
        # The trainer otherwise assigns continuation IDs in hash-map order, changing
        # merge tie-breaks. Reserve base IDs up front on a training-only tokenizer.
        alphabet = sorted({char for word in counts for char in word})
        continuations = sorted({f"##{char}" for word in counts for char in word[1:]})
        trainer = WordPieceTrainer(
            vocab_size=self.vocab_size,
            special_tokens=[*BERT_SPECIAL_TOKENS, *alphabet, *continuations],
            show_progress=False,
        )
        tokenizer = Tokenizer(WordPiece(unk_token=BERT_UNK_TOKEN))
        tokenizer.train_from_iterator(counts.elements(), trainer=trainer)
        return tokenizer.get_vocab()
