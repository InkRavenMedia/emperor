import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from emperor.datasets.image.classification import STL10, STL10Unlabeled
from support.dataset_metadata import offline_dataset_metadata


class STL10DatasetTests(unittest.TestCase):
    def test_labeled_fit_uses_only_training_images_and_has_an_official_test_split(self):
        with tempfile.TemporaryDirectory() as root:
            with offline_dataset_metadata(STL10, Path(root), seed=None) as data:
                labels = self._assert_fit_and_validation(data, split="train", size=40)
                self.assertTrue(((0 <= labels) & (labels < 10)).all())
                data.setup("test")
                test = data.test_dataloader().dataset
                self.assertEqual(test.split, "test")
                self.assertEqual(len(test), 12)

    def test_holdout_requires_two_images_and_always_retains_one(self):
        data = STL10(batch_size=1, seed=0)
        self.assertEqual(data._text_labels([0, 9]), ["0", "9"])
        with patch("torchvision.datasets.STL10", side_effect=[range(1), range(2)]):
            with self.assertRaisesRegex(ValueError, "at least two"):
                data.setup("validate")
            data.setup("fit")
        self.assertEqual((len(data.train), len(data.val)), (1, 1))
        self.assertNotEqual(data.train.indices, data.val.indices)

    def test_unlabeled_fit_uses_only_unlabeled_images(self):
        with tempfile.TemporaryDirectory() as root:
            with offline_dataset_metadata(
                STL10Unlabeled, Path(root), seed=None
            ) as data:
                labels = self._assert_fit_and_validation(
                    data, split="unlabeled", size=50
                )
                self.assertTrue((labels == -1).all())
                self.assertFalse(data.supports_test)

    def _assert_fit_and_validation(self, data, *, split: str, size: int):
        data.prepare_data()
        data.setup("fit")
        self.assertEqual(data.train.dataset.split, split)
        self.assertEqual(data.val.dataset.split, split)
        train_indices, val_indices = set(data.train.indices), set(data.val.indices)
        self.assertTrue(train_indices.isdisjoint(val_indices))
        self.assertEqual(train_indices | val_indices, set(range(size)))
        self.assertEqual(len(val_indices), size // 10)

        data.setup("validate")
        self.assertEqual(set(data.val.indices), val_indices)
        images, labels = next(iter(data.val_dataloader()))
        self.assertEqual(images.shape, (2, 3, 32, 32))
        self.assertEqual(images.dtype, torch.float32)
        return labels
