from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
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


def train_local_wordpiece_tokenizer(
    text_units: Iterable[str],
    vocab_size: int = BERT_PRETRAINING_TARGET_VOCAB_SIZE,
) -> WordPieceTokenizer:
    """Train reproducible WordPiece IDs with the same BERT word boundaries."""
    normalizer = BertNormalizer(lowercase=True)
    pre_tokenizer = BertPreTokenizer()
    counts = _word_counts(text_units, normalizer, pre_tokenizer)
    vocabulary = _train_vocabulary(counts, vocab_size)

    tokenizer = Tokenizer(WordPiece(vocab=vocabulary, unk_token=BERT_UNK_TOKEN))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pre_tokenizer
    tokenizer.add_special_tokens(BERT_SPECIAL_TOKENS)
    return tokenizer


def _word_counts(
    text_units: Iterable[str], normalizer: Normalizer, pre_tokenizer: PreTokenizer
) -> Counter[str]:
    units = normalise_text_units(text_units)
    counts: Counter[str] = Counter()
    for unit in chain((next(units, BERT_UNK_TOKEN),), units):
        text = normalizer.normalize_str(unit)
        counts.update(word for word, _ in pre_tokenizer.pre_tokenize_str(text))
    return counts


def _train_vocabulary(counts: Counter[str], vocab_size: int) -> dict[str, int]:
    # The trainer otherwise assigns continuation IDs in hash-map order, changing
    # merge tie-breaks. Reserve base IDs up front on a training-only tokenizer.
    alphabet = sorted({char for word in counts for char in word})
    continuations = sorted({f"##{char}" for word in counts for char in word[1:]})
    trainer = WordPieceTrainer(
        vocab_size=vocab_size,
        special_tokens=[*BERT_SPECIAL_TOKENS, *alphabet, *continuations],
        show_progress=False,
    )
    tokenizer = Tokenizer(WordPiece(unk_token=BERT_UNK_TOKEN))
    tokenizer.train_from_iterator(counts.elements(), trainer=trainer)
    return tokenizer.get_vocab()


def normalise_text_units(text_units: Iterable[str]) -> Iterator[str]:
    for unit in text_units:
        unit = str(unit).strip()
        if unit:
            yield unit
