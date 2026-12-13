from collections.abc import Iterable, Sequence
from typing import TypedDict

import torch

from emperor.datasets._vocabulary import Vocabulary
from emperor.datasets.text._paired import PairedTextAdapter, SentencePairDataset
from emperor.datasets.text._rows import RowProvider


class _SimilarityRow(TypedDict):
    sentence1: str
    sentence2: str
    label: float


class STSb(PairedTextAdapter[_SimilarityRow]):
    vocab_size: int = 19658
    num_classes: int = 1
    sequence_length: int = 64

    def __init__(self, batch_size: int = 64, sequence_length: int = 64) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        super().__init__(batch_size, RowProvider("glue", "stsb"))
        self.sequence_length = sequence_length

    @staticmethod
    def _texts(row: _SimilarityRow) -> tuple[str, str]:
        return row["sentence1"], row["sentence2"]

    @staticmethod
    def _normalized_score(row: _SimilarityRow) -> torch.Tensor:
        return torch.tensor(row["label"] / 5.0, dtype=torch.float32)

    def _build_dataset(
        self, rows: Sequence[_SimilarityRow], vocab: Vocabulary
    ) -> SentencePairDataset[_SimilarityRow]:
        return SentencePairDataset(
            rows,
            self.tokenizer,
            vocab,
            self.sequence_length,
            self._texts,
            self._normalized_score,
        )

    def _text_labels(self, indices: Iterable[float | torch.Tensor]) -> list[str]:
        return [f"{float(score):.2f}" for score in indices]
