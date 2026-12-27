from collections.abc import Sequence
from typing import TypedDict

import torch
from torch.utils.data import Dataset

from emperor.datasets._vocabulary import Tokenizer, Vocabulary
from emperor.datasets.text._paired import PairedTextAdapter
from emperor.datasets.text._rows import RowProvider
from emperor.datasets.text._validation import QuestionAnsweringValidator
from emperor.datasets.text.question_answering._answer_spans import (
    AnswerSpanAligner,
    TokenSpan,
)


class _Answers(TypedDict):
    answer_start: list[int]
    text: list[str]


class _QuestionRow(TypedDict):
    context: str
    question: str
    answers: _Answers


_AnswerItem = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class _QuestionAnswerEncoder:
    def __init__(
        self,
        tokenizer: Tokenizer,
        vocab: Vocabulary,
        context_length: int,
        question_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.context_length = context_length
        self.question_length = question_length

    def encode(self, sample: _QuestionRow) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.vocab.encode_text(
                sample["context"], self.tokenizer, self.context_length
            ),
            self.vocab.encode_text(
                sample["question"], self.tokenizer, self.question_length
            ),
        )


class SQuADv1Dataset(Dataset[_AnswerItem]):
    def __init__(
        self,
        samples: Sequence[_QuestionRow],
        encoder: _QuestionAnswerEncoder,
        answer_span_aligner: AnswerSpanAligner,
    ) -> None:
        self.samples = samples
        self._encoder = encoder
        self.vocab = encoder.vocab
        self._sample_spans: list[tuple[int, TokenSpan]] = []
        for sample_index, sample in enumerate(samples):
            span = answer_span_aligner.first_in_window(
                sample["context"],
                sample["answers"]["answer_start"],
                sample["answers"]["text"],
            )
            if span is not None:
                self._sample_spans.append((sample_index, span))

    def __len__(self) -> int:
        return len(self._sample_spans)

    def __getitem__(self, index: int) -> _AnswerItem:
        sample_index, span = self._sample_spans[index]
        context, question = self._encoder.encode(self.samples[sample_index])
        return (
            context,
            question,
            torch.tensor(span.start, dtype=torch.long),
            torch.tensor(span.end, dtype=torch.long),
        )


class SQuADv2Dataset(Dataset[_AnswerItem]):
    def __init__(
        self,
        samples: Sequence[_QuestionRow],
        encoder: _QuestionAnswerEncoder,
        answer_span_aligner: AnswerSpanAligner,
    ) -> None:
        self.samples = samples
        self._encoder = encoder
        self.vocab = encoder.vocab
        self._answer_span_aligner = answer_span_aligner

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> _AnswerItem:
        sample = self.samples[index]
        context, question = self._encoder.encode(sample)
        span = self._answer_span_aligner.first_in_window(
            sample["context"],
            sample["answers"]["answer_start"],
            sample["answers"]["text"],
        )
        start, end = (-1, -1) if span is None else (span.start, span.end)
        return (
            context,
            question,
            torch.tensor(start, dtype=torch.long),
            torch.tensor(end, dtype=torch.long),
        )


class QuestionAnsweringAdapter(PairedTextAdapter[_QuestionRow]):
    VALIDATOR = QuestionAnsweringValidator

    num_classes: int = 2
    context_length: int = 384
    question_length: int = 64
    _source_name: str
    _item_dataset_type: type[SQuADv1Dataset] | type[SQuADv2Dataset]

    def __init__(
        self,
        batch_size: int = 32,
        context_length: int = 384,
        question_length: int = 64,
    ) -> None:
        self.VALIDATOR.validate_question_and_context_lengths(
            question_length, context_length
        )
        super().__init__(batch_size, RowProvider(self._source_name))
        self.context_length = context_length
        self.question_length = question_length

    @staticmethod
    def _texts(row: _QuestionRow) -> tuple[str, str]:
        return row["context"], row["question"]

    def _build_dataset(
        self, rows: Sequence[_QuestionRow], vocab: Vocabulary
    ) -> SQuADv1Dataset | SQuADv2Dataset:
        encoder = _QuestionAnswerEncoder(
            self.tokenizer,
            vocab,
            self.context_length,
            self.question_length,
        )
        aligner = AnswerSpanAligner(self.tokenizer, self.context_length)
        return self._item_dataset_type(rows, encoder, aligner)
