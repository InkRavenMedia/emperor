from collections.abc import Iterable, Sequence
from typing import TypedDict

import torch

from emperor.datasets._vocabulary import Vocabulary
from emperor.datasets.text._paired import PairedTextAdapter, SentencePairDataset
from emperor.datasets.text._rows import RowProvider

_LABEL_NAMES = ("entailment", "neutral", "contradiction")


class _NLIRow(TypedDict):
    premise: str
    hypothesis: str
    label: int


class NLIAdapter(PairedTextAdapter[_NLIRow]):
    num_classes = len(_LABEL_NAMES)
    sequence_length: int = 64
    _source_name: str

    def __init__(self, batch_size: int = 64, sequence_length: int = 64) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        super().__init__(batch_size, RowProvider(self._source_name))
        self.sequence_length = sequence_length

    @staticmethod
    def _texts(row: _NLIRow) -> tuple[str, str]:
        return row["premise"], row["hypothesis"]

    @staticmethod
    def _label(row: _NLIRow) -> torch.Tensor:
        label = row["label"]
        if not 0 <= label < len(_LABEL_NAMES):
            raise KeyError(label)
        return torch.tensor(label, dtype=torch.long)

    def _build_dataset(
        self, rows: Sequence[_NLIRow], vocab: Vocabulary
    ) -> SentencePairDataset[_NLIRow]:
        # Unlabelled pairs contribute vocabulary but never supervised targets.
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
