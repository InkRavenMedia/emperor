from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from typing import Generic, TypeVar, cast

import torch
from torch.utils.data import DataLoader, Dataset

from emperor.datasets._base import DataModule
from emperor.datasets._vocabulary import (
    Tokenizer,
    Vocabulary,
)
from emperor.datasets.text._rows import RowProvider
from emperor.datasets.text._validation import PairedTextValidator

_Row = TypeVar("_Row")
TextItem = tuple[torch.Tensor, ...]


class PairedTextAdapter(DataModule, Generic[_Row], ABC):
    VALIDATOR = PairedTextValidator

    _validation_split = "validation"
    _specials: tuple[str, ...] = ("<unk>", "<pad>")
    _max_tokens: int | None = None
    num_classes: int
    train: Dataset[TextItem]
    val: Dataset[TextItem]

    def __init__(self, batch_size: int, provider: RowProvider[_Row]) -> None:
        super().__init__()
        self.VALIDATOR.validate_batch_size(batch_size)
        self.batch_size = batch_size
        self._provider = provider
        self.tokenizer = Vocabulary.basic_english_tokenizer()
        self.vocab: Vocabulary | None = None
        self._validation_vocab = False

    def prepare_data(self) -> None:
        self._provider.load("train")
        self._provider.load(self._validation_split)

    def _setup_fit(self) -> None:
        training = self._provider.load("train")
        validation = self._provider.load(self._validation_split)
        vocab = self._build_vocab(training, training=True)
        self.train = self._build_dataset(training, vocab)
        self.val = self._build_dataset(validation, vocab)

    def _setup_validate(self) -> None:
        validation = self._provider.load(self._validation_split)
        vocab = self._build_vocab(validation)
        self.val = self._build_dataset(validation, vocab)

    def _build_vocab(
        self, rows: Sequence[_Row], *, training: bool = False
    ) -> Vocabulary:
        if self.vocab is not None and not (training and self._validation_vocab):
            return self.vocab
        sequences = (self.tokenizer(text) for row in rows for text in self._texts(row))
        vocab = Vocabulary.from_tokens(
            sequences, specials=self._specials, max_tokens=self._max_tokens
        )
        self._resolve_metadata(
            vocab_size=len(vocab), num_classes=self._class_count(vocab)
        )
        self._validation_vocab = not training
        self.vocab = vocab
        return vocab

    def _class_count(self, vocab: Vocabulary) -> int:
        return self.num_classes

    @staticmethod
    @abstractmethod
    def _texts(row: _Row) -> tuple[str, str]:
        pass

    @abstractmethod
    def _build_dataset(
        self, rows: Sequence[_Row], vocab: Vocabulary
    ) -> Dataset[TextItem]:
        pass

    def get_dataloader(self, train: bool) -> DataLoader[TextItem]:
        return self.standard_loader(
            self.train if train else self.val,
            train=train,
        )

    def _text_labels(self, indices: Iterable[int | torch.Tensor]) -> list[str]:
        self.VALIDATOR.validate_label_vocabulary(self.vocab)
        vocabulary = cast(Vocabulary, self.vocab)
        return [vocabulary.lookup_token(int(index)) for index in indices]


class SentencePairDataset(Dataset[TextItem], Generic[_Row]):
    def __init__(
        self,
        rows: Sequence[_Row],
        tokenizer: Tokenizer,
        vocab: Vocabulary,
        sequence_length: int,
        texts: Callable[[_Row], tuple[str, str]],
        target: Callable[[_Row], torch.Tensor],
    ) -> None:
        self.samples = rows
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.sequence_length = sequence_length
        self._texts = texts
        self._target = target

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.samples[index]
        first, second = self._texts(row)
        return (
            self.vocab.encode_text(first, self.tokenizer, self.sequence_length),
            self.vocab.encode_text(second, self.tokenizer, self.sequence_length),
            self._target(row),
        )
