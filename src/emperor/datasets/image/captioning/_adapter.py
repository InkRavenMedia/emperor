"""One vocabulary per fitted caption task, with random training captions."""

import random
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Protocol

from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from emperor.datasets._base import DataModule
from emperor.datasets._vocabulary import (
    Tokenizer,
    Vocabulary,
)
from emperor.datasets.image._transforms import (
    ImageNetNormalization,
    ImageTransform,
)


class CaptionSource(Protocol):
    @abstractmethod
    def __len__(self) -> int:
        """Return the number of images."""

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[Tensor, Sequence[str]]:
        """Return one transformed image with all reference captions."""


class _CaptionDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        source: CaptionSource,
        tokenizer: Tokenizer,
        vocab: Vocabulary,
        length: int,
        *,
        train: bool,
    ) -> None:
        self.source = source
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.length = length
        self.train = train

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image, captions = self.source[index]
        caption = random.choice(captions) if self.train else captions[0]
        return image, self.vocab.encode_text(caption, self.tokenizer, self.length)


class CaptionAdapter(DataModule, ABC):
    default_width: int = 224
    default_height: int = 224
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    sequence_length: int = 64

    def __init__(
        self,
        batch_size: int,
        sequence_length: int,
        resize: tuple[int, int],
        train_ann_file: str,
        val_ann_file: str,
        root: str = "data",
    ) -> None:
        super().__init__(root=root)
        if batch_size <= 0 or sequence_length <= 0:
            raise ValueError("batch_size and sequence_length must be positive.")
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.resize = resize
        self.train_ann_file = train_ann_file
        self.val_ann_file = val_ann_file
        self.tokenizer = Vocabulary.basic_english_tokenizer()
        self.vocab: Vocabulary | None = None
        self._validation_vocab = False

    def prepare_data(self) -> None:
        """Images and annotations are supplied locally."""

    @abstractmethod
    def _source(self, train: bool, transform: ImageTransform) -> CaptionSource:
        """Open this provider's split and annotation file."""

    def _setup_fit(self) -> None:
        transform = ImageNetNormalization.resized(self.resize)
        training = self._source(True, transform)
        validation = self._source(False, transform)
        vocab = self._build_vocab(training, train=True)
        self.train = _CaptionDataset(
            training, self.tokenizer, vocab, self.sequence_length, train=True
        )
        self.val = _CaptionDataset(
            validation, self.tokenizer, vocab, self.sequence_length, train=False
        )

    def _setup_validate(self) -> None:
        validation = self._source(False, ImageNetNormalization.resized(self.resize))
        vocab = self._build_vocab(validation)
        self.val = _CaptionDataset(
            validation, self.tokenizer, vocab, self.sequence_length, train=False
        )

    def _build_vocab(self, source: CaptionSource, *, train: bool = False) -> Vocabulary:
        if self.vocab is not None and not (train and self._validation_vocab):
            return self.vocab
        sequences = (
            self.tokenizer(caption)
            for index in range(len(source))
            for caption in source[index][1]
        )
        self.vocab = Vocabulary.from_tokens(
            sequences, specials=("<unk>", "<pad>", "<bos>", "<eos>")
        )
        self._validation_vocab = not train
        self._resolve_metadata(vocab_size=len(self.vocab), num_classes=len(self.vocab))
        return self.vocab

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return self.standard_loader(
            self.train if train else self.val,
            train=train,
        )

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        if self.vocab is None:
            raise RuntimeError("Call setup before decoding token labels.")
        return [self.vocab.lookup_token(int(index)) for index in indices]
