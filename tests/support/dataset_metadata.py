from __future__ import annotations

import gzip
import hashlib
import pickle
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from emperor.datasets.image.classification import (
    STL10,
    Cifar10,
    Cifar100,
    FashionMNIST,
    ImageNet32,
    JointImageClassification,
    JointImageClassificationWithSVHN,
    MixedImageClassification,
    MixedImageClassificationExtended,
    MixedImagePretrainingExtended,
    Mnist,
    STL10Unlabeled,
)
from emperor.datasets.text.bert_pretraining import (
    PennTreebankBertPretraining,
    WikiText2BertHierarchical,
    WikiText2BertPretraining,
    WikiText103BertHierarchical,
)
from emperor.datasets.text.language_modeling import (
    OpenWebText,
    PennTreebank,
    WikiText2,
    WikiText103,
    WikiText103Hierarchical,
)
from emperor.datasets.text.translation import (
    Multi30kDeEn,
    Multi30kEnDe,
)
from emperor.experiments import ExperimentTask

OFFLINE_TEXT_SPLITS = {
    "train": (
        "zero one two three four five",
        "six seven eight nine ten eleven",
        "twelve thirteen fourteen fifteen sixteen seventeen",
        "eighteen nineteen twenty twenty-one twenty-two twenty-three",
        "twenty-four twenty-five twenty-six twenty-seven twenty-eight twenty-nine",
    ),
    "valid": (
        "zero two four six eight ten",
        "one three five seven nine eleven",
        "twelve fourteen sixteen eighteen twenty twenty-two",
    ),
    "test": (
        "one four seven ten thirteen sixteen",
        "two five eight eleven fourteen seventeen",
        "three six nine twelve fifteen eighteen",
    ),
}

BERT_OFFLINE_TEXT_SPLITS = {
    "train": ("a b c", "d e f", "g h i", "j k l", "m n o"),
    "valid": ("a d g", "b e h", "c f i"),
    "test": ("g j m", "h k n", "i l o"),
}

DATASET_TASKS = {
    JointImageClassification: ExperimentTask.JOINT_IMAGE_CLASSIFICATION,
    JointImageClassificationWithSVHN: ExperimentTask.JOINT_IMAGE_CLASSIFICATION,
    MixedImageClassification: ExperimentTask.MIXED_IMAGE_CLASSIFICATION,
    MixedImageClassificationExtended: ExperimentTask.MIXED_IMAGE_CLASSIFICATION,
    MixedImagePretrainingExtended: ExperimentTask.MASKED_IMAGE_PRETRAINING,
    Mnist: ExperimentTask.IMAGE_CLASSIFICATION,
    FashionMNIST: ExperimentTask.IMAGE_CLASSIFICATION,
    Cifar10: ExperimentTask.IMAGE_CLASSIFICATION,
    Cifar100: ExperimentTask.IMAGE_CLASSIFICATION,
    ImageNet32: ExperimentTask.IMAGE_CLASSIFICATION,
    STL10: ExperimentTask.IMAGE_CLASSIFICATION,
    STL10Unlabeled: ExperimentTask.MASKED_IMAGE_PRETRAINING,
    PennTreebankBertPretraining: ExperimentTask.BERT_PRETRAINING,
    WikiText2BertPretraining: ExperimentTask.BERT_PRETRAINING,
    WikiText103BertHierarchical: ExperimentTask.BERT_PRETRAINING,
    WikiText2BertHierarchical: ExperimentTask.BERT_PRETRAINING,
    PennTreebank: ExperimentTask.CAUSAL_LANGUAGE_MODELING,
    WikiText2: ExperimentTask.CAUSAL_LANGUAGE_MODELING,
    WikiText103: ExperimentTask.CAUSAL_LANGUAGE_MODELING,
    WikiText103Hierarchical: ExperimentTask.CAUSAL_LANGUAGE_MODELING,
    OpenWebText: ExperimentTask.CAUSAL_LANGUAGE_MODELING,
    Multi30kDeEn: ExperimentTask.TEXT_TRANSLATION,
    Multi30kEnDe: ExperimentTask.TEXT_TRANSLATION,
}


@dataclass(frozen=True)
class _VisionSpec:
    patch_target: str
    mode: str
    size: tuple[int, int]
    num_classes: int


@dataclass(frozen=True)
class _Multi30kFile:
    split: str
    language: str
    filename: str
    sha256: str
    line_count: int

    @property
    def url(self) -> str:
        return f"https://offline.invalid/{self.filename}"

    @property
    def text_filename(self) -> str:
        return self.filename.removesuffix(".gz")


_STL10_SPEC = _VisionSpec(
    "emperor.datasets.image.classification._stl10.datasets.STL10",
    "RGB",
    (96, 96),
    10,
)
_VISION_SPECS = {
    Mnist: _VisionSpec(
        "emperor.datasets.image.classification._mnist.datasets.MNIST",
        "L",
        (28, 28),
        10,
    ),
    FashionMNIST: _VisionSpec(
        "emperor.datasets.image.classification._fashion_mnist.datasets.FashionMNIST",
        "L",
        (28, 28),
        10,
    ),
    Cifar10: _VisionSpec(
        "emperor.datasets.image.classification._cifar_10.datasets.CIFAR10",
        "RGB",
        (32, 32),
        10,
    ),
    Cifar100: _VisionSpec(
        "emperor.datasets.image.classification._cifar_100.datasets.CIFAR100",
        "RGB",
        (32, 32),
        100,
    ),
    STL10: _STL10_SPEC,
    STL10Unlabeled: _STL10_SPEC,
    JointImageClassificationWithSVHN.sources["svhn"]: _VisionSpec(
        "emperor.datasets.image.classification._svhn.datasets.SVHN",
        "RGB",
        (32, 32),
        10,
    ),
}


class _OfflineVisionDataset(Dataset):
    def __init__(
        self,
        *,
        train: bool | None = None,
        split: str = "train",
        transform=None,
        spec: _VisionSpec,
        **_kwargs,
    ) -> None:
        self.split = split if train is None else ("train" if train else "test")
        self.train = self.split == "train"
        self.transform = transform
        self.spec = spec
        self.length = {"train": 40, "test": 12, "extra": 23, "unlabeled": 50}[
            self.split
        ]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        pixel = (index * 5 + (0 if self.train else 1)) % 256
        color = pixel if self.spec.mode == "L" else (pixel, pixel, pixel)
        image = Image.new(self.spec.mode, self.spec.size, color=color)
        if self.transform is not None:
            image = self.transform(image)
        return image, -1 if self.split == "unlabeled" else index % self.spec.num_classes


@dataclass
class _OfflineLegacyExample:
    text: list[str]


class _OfflineLegacyDataset:
    def __init__(self, text_units: tuple[str, ...]) -> None:
        tokens = []
        for text_unit in text_units:
            tokens.extend(text_unit.split())
            tokens.append("<eos>")
        self.examples = [_OfflineLegacyExample(tokens)]


class _OfflineLegacyTextSource:
    @classmethod
    def splits(cls, _text_field, root):
        del root
        return tuple(
            _OfflineLegacyDataset(BERT_OFFLINE_TEXT_SPLITS[split])
            for split in ("train", "valid", "test")
        )


def _offline_modern_text_source(*, root, split):
    del root
    return iter(OFFLINE_TEXT_SPLITS[split])


def _causal_source_module(dataset_type: type) -> tuple[ModuleType, str]:
    module = __import__(dataset_type.__module__, fromlist=["*"])
    source_name = {
        PennTreebank: "PennTreebankDataset",
        WikiText2: "WikiText2Dataset",
        WikiText103: "WikiText103Dataset",
        OpenWebText: "OpenWebTextDataset",
    }[dataset_type]
    return module, source_name


def _translation_archives() -> tuple[dict[str, bytes], tuple[_Multi30kFile, ...]]:
    text = {
        "train.de.gz": "Hallo Welt\nEin rotes Haus\nKleine Katze\nVogel fliegt\n",
        "train.en.gz": "Hello world\nA red house\nSmall cat\nBird flies\n",
        "val.de.gz": "Noch eins\nGuten Morgen\n",
        "val.en.gz": "One more\nGood morning\n",
        "test_2016_flickr.de.gz": "Test Satz\n",
        "test_2016_flickr.en.gz": "Test sentence\n",
    }
    archives = {
        name: gzip.compress(value.encode("utf-8"), mtime=0)
        for name, value in text.items()
    }
    split_by_name = {
        "train.de.gz": ("train", "de", 4),
        "train.en.gz": ("train", "en", 4),
        "val.de.gz": ("val", "de", 2),
        "val.en.gz": ("val", "en", 2),
        "test_2016_flickr.de.gz": ("test", "de", 1),
        "test_2016_flickr.en.gz": ("test", "en", 1),
    }
    files = tuple(
        _Multi30kFile(
            split=split,
            language=language,
            filename=name,
            sha256=hashlib.sha256(archives[name]).hexdigest(),
            line_count=line_count,
        )
        for name, (split, language, line_count) in split_by_name.items()
    )
    return archives, files


def write_imagenet32_fixture(root: Path) -> None:
    directory = root / "imagenet32"
    directory.mkdir(parents=True)
    pixels = np.zeros((2, 3, 32, 32), dtype=np.uint8)
    pixels[0, :, 1, 2] = [31, 127, 255]
    pixels[1, :, 2, 1] = [4, 8, 16]
    data = pixels.reshape(2, 3072)
    for index in range(1, 11):
        with (directory / f"train_data_batch_{index}").open("wb") as file:
            pickle.dump({"data": data, "labels": [index, index + 10]}, file)
    with (directory / "val_data").open("wb") as file:
        pickle.dump({"data": data, "labels": [1000, 1]}, file)


@contextmanager
def offline_dataset_metadata(
    dataset_type: type,
    root: Path,
    *,
    seed: int | None,
) -> Iterator[object]:
    if (
        issubclass(dataset_type, JointImageClassification)
        or dataset_type in _VISION_SPECS
    ):
        sources = (
            dataset_type.sources.values()
            if issubclass(dataset_type, JointImageClassification)
            else (dataset_type,)
        )
        with ExitStack() as patches:
            for source_type in sources:
                if source_type is ImageNet32:
                    write_imagenet32_fixture(root)
                    continue
                spec = _VISION_SPECS[source_type]
                patches.enter_context(
                    patch(
                        spec.patch_target,
                        side_effect=partial(_OfflineVisionDataset, spec=spec),
                    )
                )
            dataset = dataset_type(batch_size=2, seed=seed)
            dataset.root = str(root)
            dataset.num_workers = 0
            yield dataset
        return

    if dataset_type is ImageNet32:
        write_imagenet32_fixture(root)
        yield ImageNet32(batch_size=2, seed=seed, root=root, num_workers=0)
        return

    if dataset_type in (PennTreebank, WikiText2, WikiText103, OpenWebText):
        module, source_name = _causal_source_module(dataset_type)
        with patch.object(module, source_name, _offline_modern_text_source):
            yield dataset_type(
                batch_size=2,
                sequence_length=4,
                root=str(root),
                num_workers=0,
                drop_last=False,
                seed=seed,
            )
        return

    if dataset_type in (
        WikiText103Hierarchical,
        WikiText103BertHierarchical,
        WikiText2BertHierarchical,
    ):
        from datasets import Dataset as ArrowDataset

        rows_by_split = BERT_OFFLINE_TEXT_SPLITS
        if dataset_type is WikiText103Hierarchical:
            rows_by_split = {
                name: tuple(f"= {word} =\n" for word in ("Alpha", "Beta", "Gamma"))
                for name in BERT_OFFLINE_TEXT_SPLITS
            }
        sources = {
            split: ArrowDataset.from_dict({"text": list(rows)})
            for split, rows in rows_by_split.items()
        }

        def wiki_source(_data, split):
            return sources["valid" if split == "validation" else split]

        with patch.object(dataset_type, "_dataset", wiki_source):
            yield dataset_type(
                batch_size=2, sequence_length=10, root=str(root), num_workers=0, seed=seed
            )
        return

    if dataset_type in (
        PennTreebankBertPretraining,
        WikiText2BertPretraining,
    ):
        with patch.object(dataset_type, "torchtext_dataset", _OfflineLegacyTextSource):
            yield dataset_type(
                batch_size=2,
                sequence_length=10,
                target_vocab_size=64,
                root=str(root),
                num_workers=0,
                drop_last=False,
                seed=seed,
            )
        return

    if dataset_type in (Multi30kDeEn, Multi30kEnDe):
        archives, files = _translation_archives()

        def downloader(url: str, destination: Path) -> None:
            destination.write_bytes(archives[url.rsplit("/", 1)[-1]])

        with patch.object(dataset_type, "files", files):
            yield dataset_type(
                batch_size=2,
                source_sequence_length=7,
                target_sequence_length=6,
                root=root,
                num_workers=0,
                downloader=downloader,
                seed=seed,
            )
        return

    raise AssertionError(
        "Declared Dataset Metadata has no deterministic offline fixture: "
        f"{dataset_type.__module__}.{dataset_type.__qualname__}"
    )


__all__ = ["DATASET_TASKS", "offline_dataset_metadata", "write_imagenet32_fixture"]
