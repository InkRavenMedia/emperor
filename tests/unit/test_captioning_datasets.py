from __future__ import annotations

import unittest
from dataclasses import dataclass
from unittest.mock import patch

import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from emperor.datasets.image.captioning._coco_captions import CocoCaptions
from emperor.datasets.image.captioning._flickr8k import Flickr8k
from emperor.datasets.image.captioning._flickr30k import Flickr30k


@dataclass(frozen=True)
class _CaptioningCase:
    dataset_type: type
    patch_target: str


_CASES = (
    _CaptioningCase(
        CocoCaptions,
        "torchvision.datasets.CocoCaptions",
    ),
    _CaptioningCase(
        Flickr30k,
        "torchvision.datasets.Flickr30k",
    ),
    _CaptioningCase(
        Flickr8k,
        "torchvision.datasets.Flickr8k",
    ),
)


class _OfflineCaptionSource:
    def __init__(self, transform, split: str) -> None:
        self.transform = transform
        self.split = split
        self.samples = (
            ("alpha beta", "gamma delta"),
            ("beta gamma", "delta alpha") if split == "train" else ("heldout", "beta"),
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image = Image.new("RGB", (10, 12), color=(index, 64, 128))
        if self.transform is not None:
            image = self.transform(image)
        return image, list(self.samples[index])


class _CaptionSourceFactory:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, *_args, transform=None, **kwargs):
        self.calls.append(kwargs)
        annotation = kwargs.get("annFile", kwargs.get("ann_file", ""))
        split = "train" if "train" in str(annotation) else "validation"
        return _OfflineCaptionSource(transform, split)


class CaptioningDatasetTests(unittest.TestCase):
    def test_manual_prepare_is_offline_and_fit_exposes_canonical_batches(self) -> None:
        for case in _CASES:
            with self.subTest(dataset=case.dataset_type.__name__):
                factory = _CaptionSourceFactory()
                dataset = case.dataset_type(
                    batch_size=2,
                    sequence_length=5,
                    resize=(6, 8),
                )
                dataset.num_workers = 0

                with patch(case.patch_target, side_effect=factory):
                    dataset.prepare_data()
                    self.assertEqual(factory.calls, [])
                    dataset.setup("fit")

                self.assertEqual(len(factory.calls), 2)
                self.assertIsInstance(dataset.train_dataloader().sampler, RandomSampler)
                self.assertIsInstance(
                    dataset.val_dataloader().sampler,
                    SequentialSampler,
                )
                images, captions = next(iter(dataset.val_dataloader()))
                self.assertEqual(images.shape, torch.Size([2, 3, 6, 8]))
                self.assertEqual(images.dtype, torch.float32)
                self.assertEqual(captions.shape, torch.Size([2, 5]))
                self.assertEqual(captions.dtype, torch.long)
                self.assertEqual(
                    dataset._text_labels(captions[0, :2]),
                    ["alpha", "beta"],
                )
                self.assertEqual(
                    dataset.resolved_metadata.vocab_size,
                    len(dataset.vocab),
                )
                self.assertEqual(
                    dataset.resolved_metadata.num_classes,
                    len(dataset.vocab),
                )

    def test_training_selects_one_caption_and_validation_uses_the_first(self) -> None:
        for case in _CASES:
            with self.subTest(dataset=case.dataset_type.__name__):
                factory = _CaptionSourceFactory()
                dataset = case.dataset_type(sequence_length=4)
                with patch(case.patch_target, side_effect=factory):
                    dataset.setup("fit")

                with patch(
                    "emperor.datasets.image.captioning._adapter.random.choice",
                    side_effect=lambda values: values[-1],
                ):
                    _, training_caption = dataset.train[0]
                _, validation_caption = dataset.val[0]

                self.assertEqual(
                    dataset._text_labels(training_caption[:2]),
                    ["gamma", "delta"],
                )
                self.assertEqual(
                    dataset._text_labels(validation_caption[:2]),
                    ["alpha", "beta"],
                )

    def test_validation_only_builds_a_local_schema_and_source_errors_propagate(
        self,
    ) -> None:
        for case in _CASES:
            with self.subTest(dataset=case.dataset_type.__name__):
                factory = _CaptionSourceFactory()
                dataset = case.dataset_type(batch_size=1, sequence_length=4)
                dataset.num_workers = 0
                with patch(case.patch_target, side_effect=factory):
                    dataset.setup("validate")

                self.assertEqual(len(factory.calls), 1)
                self.assertEqual(len(dataset.val_dataloader()), 2)
                self.assertIsNotNone(dataset.vocab)

                unavailable = case.dataset_type()
                with (
                    patch(case.patch_target, side_effect=FileNotFoundError("missing")),
                    self.assertRaisesRegex(FileNotFoundError, "missing"),
                ):
                    unavailable.setup("validate")

    def test_fit_replaces_validation_vocabulary_and_keeps_small_batches(self):
        for case in _CASES:
            with (
                self.subTest(dataset=case.dataset_type.__name__),
                patch(case.patch_target, side_effect=_CaptionSourceFactory()),
            ):
                dataset = case.dataset_type(batch_size=3, sequence_length=2)
                dataset.num_workers = 0
                dataset.setup("validate")
                provisional = dataset.vocab
                self.assertNotEqual(provisional["heldout"], 0)
                dataset.setup()
                vocab = dataset.vocab
                self.assertIsNot(vocab, provisional)
                self.assertIs(dataset.train.vocab, dataset.val.vocab)
                self.assertEqual(
                    dataset._text_labels(range(4)), ["<unk>", "<pad>", "<bos>", "<eos>"]
                )
                dataset.setup("validate")
                self.assertIs(dataset.vocab, vocab)
                self.assertEqual(
                    next(iter(dataset.val_dataloader()))[1][1].tolist(), [0, 1]
                )


def test_flickr_reads_local_annotations_with_the_installed_provider(tmp_path):
    Image.new("RGB", (4, 3)).save(tmp_path / "1_image.jpg")
    for adapter, annotation in [
        (Flickr8k, "<table><a>photo/1/</a><li>Some caption</li></table>"),
        (Flickr30k, "1_image.jpg#0\tSome caption\n"),
    ]:
        path = tmp_path / "captions"
        path.write_text(annotation)
        module = adapter(
            root=str(tmp_path),
            train_ann_file=str(path),
            val_ann_file=str(path),
            batch_size=1,
            resize=(4, 6),
        )
        module.num_workers = 0
        module.setup()
        images, tokens = next(iter(module.train_dataloader()))
        assert images.shape == (1, 3, 4, 6)
        assert module._text_labels(tokens[0, :3]) == ["some", "caption"] + ["<pad>"]


if __name__ == "__main__":
    unittest.main()


def test_flickr8k_default_files_use_the_provider_html_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data/flickr8k"
    root.mkdir(parents=True)
    Image.new("RGB", (4, 3)).save(root / "1_image.jpg")
    for split in ("train", "val"):
        (root / f"captions_{split}.html").write_text(
            "<table><a>photo/1/</a><li>Some caption</li></table>"
        )
    data = Flickr8k(batch_size=1)
    data.num_workers = 0
    data.setup()
    assert len(data.train) == len(data.val) == 1
