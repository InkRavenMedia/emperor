"""Train-owned vocabularies and next-token windows shared by token corpora."""

from abc import ABC, abstractmethod
from array import array
from collections.abc import Iterable, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, TensorDataset

from emperor.datasets._base import DataModule
from emperor.datasets._loading import standard_loader
from emperor.datasets._vocabulary import (
    Vocabulary,
    basic_english_tokenizer,
    build_vocabulary,
)
from emperor.datasets.text._rows import RowProvider


class CausalLanguageModeling(DataModule, ABC):
    """Build token windows. Omitted drop_last drops only the training remainder."""

    sequence_length = 35
    _vocabulary_limit: int | None = None

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 35,
        root: str = "data",
        num_workers: int = 4,
        drop_last: bool | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(root=root, num_workers=num_workers)
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0.")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be greater than 0.")
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.drop_last = drop_last
        self.seed = None if seed is None else int(seed)
        self.tokenizer = basic_english_tokenizer()
        self.vocab: Vocabulary | None = None

    @abstractmethod
    def _dataset(self, split: str) -> Iterable[str]:
        """Read a fresh iterator over one split, preserving provider boundaries."""

    def prepare_data(self) -> None:
        for split in ("train", "valid", "test"):
            next(iter(self._dataset(split)), None)

    def _setup_fit(self) -> None:
        self._build_vocab()
        self.train = self._build_dataset(self._dataset("train"))
        self.val = self._build_dataset(self._dataset("valid"))

    def _setup_validate(self) -> None:
        self._build_vocab()
        self.val = self._build_dataset(self._dataset("valid"))

    def _setup_test(self) -> None:
        self._build_vocab()
        self.test = self._build_dataset(self._dataset("test"))

    def _build_vocab(self) -> Vocabulary:
        if self.vocab is None:
            self.vocab = build_vocabulary(
                (self.tokenizer(text) for text in self._dataset("train")),
                specials=["<unk>"],
                max_tokens=self._vocabulary_limit,
            )
            size = len(self.vocab)
            self._resolve_metadata(
                vocab_size=size, flattened_input_dim=size, num_classes=size
            )
        return self.vocab

    def _build_dataset(self, data_iter: Iterable[str]) -> TensorDataset:
        vocabulary = self.vocab
        if vocabulary is None:
            raise RuntimeError("Vocabulary must be built before the dataset.")
        # Keep one contiguous ID buffer. Inputs and targets share all but the
        # first and last token, including the boundary between adjacent windows.
        ids = array(
            "q",
            (vocabulary[token] for text in data_iter for token in self.tokenizer(text)),
        )
        window = self.sequence_length
        if len(ids) <= window:
            return TensorDataset(
                torch.empty((0, window), dtype=torch.long),
                torch.empty((0, window), dtype=torch.long),
            )
        usable = (len(ids) - 1) // window * window
        data = torch.frombuffer(ids, dtype=torch.long, count=usable + 1)
        return TensorDataset(data[:-1].view(-1, window), data[1:].view(-1, window))

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return self._loader(self.train if train else self.val, train)

    def _get_test_dataloader(self) -> DataLoader[object]:
        return self._loader(self.test, train=False)

    def _loader(self, data: TensorDataset, train: bool) -> DataLoader[object]:
        return standard_loader(
            data,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            train=train,
            seed=self.seed,
            drop_last=self.drop_last,
        )

    def _text_labels(self, indices: Iterable[int | torch.Tensor]) -> list[str]:
        vocabulary = self.vocab
        if vocabulary is None:
            raise RuntimeError("Vocabulary must be built before decoding IDs.")
        return [vocabulary.lookup_token(int(index)) for index in indices]

    def encode_text(self, text: str) -> list[int]:
        vocabulary = self._build_vocab()
        return vocabulary(self.tokenizer(text))

    def decode_ids(self, token_ids: Sequence[int] | torch.Tensor) -> str:
        return " ".join(self._text_labels(int(token) for token in token_ids))

    def decode_batch(
        self, batch_token_ids: Sequence[Sequence[int]] | torch.Tensor
    ) -> list[str]:
        return [self.decode_ids(token_ids) for token_ids in batch_token_ids]


class WikiTextLanguageModeling(CausalLanguageModeling):
    """Read the pre-tokenized WikiText subsets using the same split names."""

    _subset: str

    def _dataset(self, split: str) -> Iterable[str]:
        source = RowProvider[Mapping[str, str]]("Salesforce/wikitext", self._subset)
        name = "validation" if split == "valid" else split
        return (row["text"] for row in source.load(name, cache_dir=self.root))
