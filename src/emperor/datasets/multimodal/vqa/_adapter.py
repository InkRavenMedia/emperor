"""Visual question answering with labels resolved from the training split."""

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from emperor.datasets._base import DataModule
from emperor.datasets._loading import standard_loader
from emperor.datasets._vocabulary import (
    Vocabulary,
    basic_english_tokenizer,
    build_vocabulary,
    encode_text,
)
from emperor.datasets.image._transforms import (
    ImageTransform,
    normalized_image_transform,
)


@dataclass(frozen=True)
class QuestionSplit:
    """Keep the original question and answer counts separate from matched rows."""

    image_root: str
    questions: Iterable[str]
    answers: Iterable[str]
    rows: Iterable[tuple[str, str, str]]


class QuestionDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    def __init__(
        self,
        samples: list[tuple[str, Tensor, Tensor]],
        image_root: str | Path,
        transform: ImageTransform,
    ) -> None:
        self.samples = samples
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        path, tokens, label = self.samples[index]
        with Image.open(self.image_root / path) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, tokens, label


class QuestionAdapter(DataModule, ABC):
    default_width: int = 224
    default_height: int = 224
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    question_length: int = 20

    def __init__(
        self,
        batch_size: int,
        question_length: int,
        resize: tuple[int, int],
        num_answer_classes: int,
    ) -> None:
        super().__init__()
        if batch_size <= 0 or question_length <= 0 or num_answer_classes < 0:
            raise ValueError(
                "Batch and question lengths must be positive and the answer cap non-negative."
            )
        self.batch_size = batch_size
        self.question_length = question_length
        self.resize = resize
        self.num_answer_classes = num_answer_classes
        self.tokenizer = basic_english_tokenizer()
        self.question_vocab: Vocabulary | None = None
        self.answer_vocab: dict[str, int] = {}
        self._validation_vocab = False

    def prepare_data(self) -> None:
        """Both questions and images are supplied locally."""

    @abstractmethod
    def _read_split(self, train: bool) -> QuestionSplit:
        """Match questions to the provider's images and answers."""

    def _setup_fit(self) -> None:
        training = self._read_split(True)
        validation = self._read_split(False)
        self._build_vocabs(training.questions, training.answers, train=True)
        self.train = self._dataset(training)
        self.val = self._dataset(validation)

    def _setup_validate(self) -> None:
        validation = self._read_split(False)
        self._build_vocabs(validation.questions, validation.answers)
        self.val = self._dataset(validation)

    def _build_vocabs(
        self, questions: Iterable[str], answers: Iterable[str], *, train: bool = False
    ) -> None:
        if self.question_vocab is not None and not (train and self._validation_vocab):
            return
        vocab = build_vocabulary(
            (self.tokenizer(question) for question in questions),
            specials=("<unk>", "<pad>"),
        )
        top_answers = Counter(answers).most_common(self.num_answer_classes)
        self.answer_vocab = {
            answer: index for index, (answer, _) in enumerate(top_answers)
        }
        self.question_vocab = vocab
        self._validation_vocab = not train
        self._resolve_metadata(
            vocab_size=len(vocab), num_classes=len(self.answer_vocab)
        )

    def _dataset(self, split: QuestionSplit) -> QuestionDataset:
        assert self.question_vocab is not None
        samples: list[tuple[str, Tensor, Tensor]] = []
        for path, question, answer in split.rows:
            if answer not in self.answer_vocab:
                continue
            tokens = encode_text(
                question, self.tokenizer, self.question_vocab, self.question_length
            )
            label = torch.tensor(self.answer_vocab[answer], dtype=torch.long)
            samples.append((path, tokens, label))
        return QuestionDataset(
            samples, split.image_root, normalized_image_transform(self.resize)
        )

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return standard_loader(
            self.train if train else self.val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            train=train,
        )

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        labels = {index: answer for answer, index in self.answer_vocab.items()}
        return [labels.get(int(index), "<unk>") for index in indices]
