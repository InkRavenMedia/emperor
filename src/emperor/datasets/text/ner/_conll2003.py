from collections.abc import Iterable, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from emperor.datasets._base import DataModule
from emperor.datasets._loading import standard_loader
from emperor.datasets.text._rows import RowProvider
from emperor.datasets.text.ner._schema import NERSample, NERSchema

_SOURCE = RowProvider[NERSample]("conll2003")
_NERItem = tuple[torch.Tensor, torch.Tensor]

# CoNLL-2003 NER tag set (BIO scheme)
_NER_TAGS = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-MISC",
    "I-MISC",
]


class _NERDataset(Dataset[_NERItem]):
    def __init__(
        self, samples: Sequence[NERSample], sequence_length: int, schema: NERSchema
    ) -> None:
        self.samples = samples
        self.sequence_length = sequence_length
        self.schema = schema

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> _NERItem:
        sample = self.samples[index]
        tokens = self.schema.encode(sample["tokens"], self.sequence_length)
        labels = sample["ner_tags"]
        labels = labels[: self.sequence_length] + [0] * max(
            0, self.sequence_length - len(labels)
        )
        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


class CoNLL2003(DataModule):
    vocab_size: int = 23624  # approximate CoNLL-2003 token vocab size
    num_classes: int = 9  # O + 4 entity types x B/I
    sequence_length: int = 128

    def __init__(
        self,
        batch_size: int = 32,
        sequence_length: int = 128,
    ) -> None:
        super().__init__()
        if batch_size <= 0 or sequence_length <= 0:
            raise ValueError("batch_size and sequence_length must be positive.")
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.schema: NERSchema | None = None

    def prepare_data(self) -> None:
        _SOURCE.load("train")
        _SOURCE.load("validation")

    def _setup_fit(self) -> None:
        train_data = _SOURCE.load("train")
        val_data = _SOURCE.load("validation")
        schema = self._build_schema(train_data)
        self.train = _NERDataset(train_data, self.sequence_length, schema)
        self.val = _NERDataset(val_data, self.sequence_length, schema)

    def _setup_validate(self) -> None:
        if self.schema is None:
            train_data = _SOURCE.load("train")
            schema = self._build_schema(train_data)
        else:
            schema = self.schema
        val_data = _SOURCE.load("validation")
        self.val = _NERDataset(val_data, self.sequence_length, schema)

    def _build_schema(self, train_data: Sequence[NERSample]) -> NERSchema:
        if self.schema is None:
            self.schema = NERSchema(train_data)
            self._resolve_metadata(
                vocab_size=self.schema.vocab_size,
                num_classes=self.num_classes,
            )
        return self.schema

    def get_dataloader(self, train: bool) -> DataLoader[_NERItem]:
        return standard_loader(
            self.train if train else self.val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            train=train,
        )

    def _text_labels(self, indices: Iterable[int | torch.Tensor]) -> list[str]:
        return [_NER_TAGS[int(index)] for index in indices]
