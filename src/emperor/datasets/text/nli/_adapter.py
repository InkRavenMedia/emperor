from collections.abc import Iterable, Sequence
from typing import TypedDict

import torch

from emperor.datasets._vocabulary import Vocabulary
from emperor.datasets.text._paired import PairedTextAdapter, SentencePairDataset
from emperor.datasets.text._rows import RowProvider
from emperor.datasets.text._validation import NaturalLanguageInferenceValidator

_LABEL_NAMES = ("entailment", "neutral", "contradiction")


class _NLIRow(TypedDict):
    premise: str
    hypothesis: str
    label: int


class NLIAdapter(PairedTextAdapter[_NLIRow]):
    VALIDATOR = NaturalLanguageInferenceValidator

    num_classes = len(_LABEL_NAMES)
    sequence_length: int = 64
    _source_name: str

    def __init__(self, batch_size: int = 64, sequence_length: int = 64) -> None:
        self.VALIDATOR.validate_sequence_length(sequence_length)
        super().__init__(batch_size, RowProvider(self._source_name))
        self.sequence_length = sequence_length

    @staticmethod
    def _texts(row: _NLIRow) -> tuple[str, str]:
        return row["premise"], row["hypothesis"]

    @classmethod
    def _label(cls, row: _NLIRow) -> torch.Tensor:
        label = row["label"]
        cls.VALIDATOR.validate_class_index(label, len(_LABEL_NAMES))
        return torch.tensor(label, dtype=torch.long)

    def _build_dataset(
        self, rows: Sequence[_NLIRow], vocab: Vocabulary
    ) -> SentencePairDataset[_NLIRow]:
        labelled = [row for row in rows if row["label"] != -1]
        return SentencePairDataset(
            labelled,
            self.tokenizer,
            vocab,
            self.sequence_length,
            self._texts,
            self._label,
        )

    def _text_labels(self, indices: Iterable[int | torch.Tensor]) -> list[str]:
        return [_LABEL_NAMES[int(index)] for index in indices]
