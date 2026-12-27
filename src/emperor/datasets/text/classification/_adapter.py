from abc import ABC, abstractmethod
from array import array
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from emperor.datasets._base import DataModule
from emperor.datasets._validation import TokenSequenceValidator
from emperor.datasets._vocabulary import (
    Vocabulary,
)


class ClassificationAdapter(DataModule, ABC):
    VALIDATOR = TokenSequenceValidator

    num_classes: int
    _labels: tuple[str, ...]

    def __init__(self, batch_size: int, sequence_length: int) -> None:
        super().__init__()
        self.VALIDATOR.validate_batch_and_sequence_lengths(batch_size, sequence_length)
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.tokenizer = Vocabulary.basic_english_tokenizer()
        self.vocab: Vocabulary | None = None
        self._source: Path | None = None

    def prepare_data(self) -> None:
        self._source = self._acquire()

    @abstractmethod
    def _acquire(self) -> Path:
        pass

    @abstractmethod
    def _rows(self, source: Path, split: str) -> Iterator[tuple[int, str]]:
        pass

    def _setup_fit(self) -> None:
        vocab = self._build_vocab()
        self.train = self._build_dataset("train", vocab)
        self.val = self._build_dataset("test", vocab)

    def _setup_validate(self) -> None:
        self.val = self._build_dataset("test", self._build_vocab())

    def _split(self, split: str) -> Iterator[tuple[int, str]]:
        if self._source is None:
            self.prepare_data()
        assert self._source is not None
        return self._rows(self._source, split)

    def _build_vocab(self) -> Vocabulary:
        if self.vocab is None:
            self.vocab = Vocabulary.from_tokens(
                (self.tokenizer(text) for _, text in self._split("train")),
                specials=("<unk>", "<pad>"),
            )
            self._resolve_metadata(
                vocab_size=len(self.vocab),
                flattened_input_dim=len(self.vocab),
                num_classes=self.num_classes,
            )
        return self.vocab

    def _build_dataset(self, split: str, vocab: Vocabulary) -> TensorDataset:
        inputs = array("q")
        labels: list[int] = []
        for label, text in self._split(split):
            tokens = vocab(self.tokenizer(text)[: self.sequence_length])
            inputs.extend(tokens)
            inputs.extend([vocab["<pad>"]] * (self.sequence_length - len(tokens)))
            labels.append(label)
        values = (
            torch.frombuffer(inputs, dtype=torch.long)
            if inputs
            else torch.empty(0, dtype=torch.long)
        )
        return TensorDataset(
            values.view(-1, self.sequence_length),
            torch.tensor(labels, dtype=torch.long),
        )

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return self.standard_loader(
            self.train if train else self.val,
            train=train,
        )

    def _text_labels(self, indices: Iterable[int | torch.Tensor]) -> list[str]:
        return [self._labels[int(index)] for index in indices]
