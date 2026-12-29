"""One-way boundary between observed words and teacher-forced output labels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Unpack

import torch
from torch import Tensor

from emperor.datasets.text._bert_vocabulary import (
    BERT_CLS_TOKEN,
    BERT_MASK_TOKEN,
    BERT_PAD_TOKEN,
    BERT_UNK_TOKEN,
)
from emperor.embedding.hierarchical.decoder import END_OF_DOCUMENT, END_OF_TOKEN

from ._masked_words import TransferOptions
from ._validation import BertPretrainingValidator


@dataclass(frozen=True)
class BertWordContext:
    input_words: tuple[tuple[str, ...], ...]
    attention_mask: Tensor
    prediction_mask: Tensor

    def to(
        self, device: torch.device | str | int, **kwargs: Unpack[TransferOptions]
    ) -> BertWordContext:
        return replace(
            self,
            attention_mask=self.attention_mask.to(device, **kwargs),
            prediction_mask=self.prediction_mask.to(device, **kwargs),
        )


@dataclass(frozen=True)
class BertPredictiveBatch:
    VALIDATOR = BertPretrainingValidator
    context: BertWordContext
    clean_words: tuple[tuple[str, ...], ...]
    labels: Tensor
    oversized_word_count: int

    def to(
        self, device: torch.device | str | int, **kwargs: Unpack[TransferOptions]
    ) -> BertPredictiveBatch:
        return replace(
            self,
            context=self.context.to(device, **kwargs),
            labels=self.labels.to(device, **kwargs),
        )

    @classmethod
    def collate(
        cls,
        documents: Sequence[Sequence[str]],
        *,
        sequence_length: int,
        continuation_length: int,
        max_token_bytes: int,
        mlm_probability: float,
        generator: torch.Generator | None = None,
    ) -> BertPredictiveBatch:
        cls.VALIDATOR.validate_hierarchical_settings(
            len(documents),
            sequence_length,
            max_token_bytes,
            mlm_probability,
            0.0,
            continuation_length,
        )
        cls.VALIDATOR.validate_prediction_length(continuation_length)
        if torch.utils.data.get_worker_info() is not None:
            generator = None
        shape = (len(documents), sequence_length)
        chosen = torch.rand(shape, generator=generator) < mlm_probability
        visible = torch.zeros(shape, dtype=torch.bool)
        horizon = sequence_length + continuation_length
        labels = torch.full(
            (len(documents), horizon, max_token_bytes + 1), -100, dtype=torch.long
        )
        clean: list[tuple[str, ...]] = []
        noisy: list[tuple[str, ...]] = []
        oversized = 0
        for row, document in enumerate(documents):
            observed = list(document[:sequence_length])
            future = document[sequence_length:horizon]
            valid = len(observed)
            visible[row, : max(1, valid)] = True
            chosen[row, valid:] = False
            for column, word in enumerate((*observed, *future)):
                encoded = word.encode("utf-8")
                if len(encoded) > max_token_bytes:
                    oversized += 1
                    if column < sequence_length:
                        observed[column] = BERT_UNK_TOKEN
                        chosen[row, column] = False
                    continue
                if column >= sequence_length or chosen[row, column]:
                    labels[row, column, : len(encoded) + 1] = torch.tensor(
                        [*encoded, END_OF_TOKEN]
                    )
            if len(future) < continuation_length:
                labels[row, sequence_length + len(future), 0] = END_OF_DOCUMENT
            if not observed:
                observed.append(BERT_CLS_TOKEN)
            observed += [BERT_PAD_TOKEN] * (sequence_length - len(observed))
            clean.append(tuple(observed))
            noisy.append(
                tuple(
                    BERT_MASK_TOKEN if chosen[row, i] else word
                    for i, word in enumerate(observed)
                )
            )
        return cls(
            BertWordContext(tuple(noisy), visible, chosen),
            tuple(clean),
            labels,
            oversized,
        )
