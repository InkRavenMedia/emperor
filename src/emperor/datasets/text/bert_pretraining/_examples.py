from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import torch
from torch import Tensor

if TYPE_CHECKING:
    from emperor.datasets.text._wordpiece import WordPieceEncoder

from emperor.datasets.text._bert_vocabulary import BertSpecialTokenIds
from emperor.datasets.text.bert_pretraining._next_sentence import (
    BertNextSentencePair,
)

_Token = TypeVar("_Token")


@dataclass(frozen=True)
class BertPretrainingExample:
    input_ids: Tensor
    token_type_ids: Tensor
    next_sentence_label: Tensor

    @classmethod
    def from_text(
        cls,
        text_units: Iterable[str],
        tokenizer: WordPieceEncoder,
        sequence_length: int,
        special_token_ids: BertSpecialTokenIds,
        random_next_probability: float = 0.5,
        rng: random.Random | None = None,
    ) -> list[BertPretrainingExample]:
        examples: list[BertPretrainingExample] = []
        pairs = BertNextSentencePair.from_text(
            text_units,
            random_next_probability=random_next_probability,
            rng=rng,
        )
        for pair in pairs:
            tokens_a = tokenizer.encode(pair.sentence_a).ids
            tokens_b = tokenizer.encode(pair.sentence_b).ids
            if not tokens_a or not tokens_b:
                continue
            try:
                input_ids, token_type_ids = cls.pair_inputs(
                    tokens_a=tokens_a,
                    tokens_b=tokens_b,
                    sequence_length=sequence_length,
                    special_token_ids=special_token_ids,
                )
            except ValueError:
                continue
            examples.append(
                cls(
                    input_ids=input_ids,
                    token_type_ids=token_type_ids,
                    next_sentence_label=torch.tensor(
                        pair.next_sentence_label,
                        dtype=torch.long,
                    ),
                )
            )
        return examples

    @classmethod
    def pair_inputs(
        cls,
        tokens_a: Sequence[int],
        tokens_b: Sequence[int],
        sequence_length: int,
        special_token_ids: BertSpecialTokenIds,
    ) -> tuple[Tensor, Tensor]:
        if sequence_length < 5:
            raise ValueError("sequence_length must be at least 5 for BERT pairs.")

        tokens_a = list(tokens_a)
        tokens_b = list(tokens_b)
        if not tokens_a or not tokens_b:
            raise ValueError("Both sentence-pair segments must contain tokens.")

        cls.truncate_longest_first(tokens_a, tokens_b, sequence_length - 3)

        input_ids = [
            special_token_ids.cls,
            *tokens_a,
            special_token_ids.sep,
            *tokens_b,
            special_token_ids.sep,
        ]
        token_type_ids = [0] * (len(tokens_a) + 2) + [1] * (len(tokens_b) + 1)
        padding_length = sequence_length - len(input_ids)
        input_ids.extend([special_token_ids.pad] * padding_length)
        token_type_ids.extend([0] * padding_length)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(
            token_type_ids,
            dtype=torch.long,
        )

    @staticmethod
    def truncate_longest_first(
        tokens_a: list[_Token],
        tokens_b: list[_Token],
        max_content_length: int,
    ) -> None:
        # Both segments are non-empty and max_content_length is at least two, so an
        # entered loop always has a longer-or-tied segment with more than one token.
        while len(tokens_a) + len(tokens_b) > max_content_length:
            if len(tokens_a) >= len(tokens_b):
                tokens_a.pop()
            else:
                tokens_b.pop()
