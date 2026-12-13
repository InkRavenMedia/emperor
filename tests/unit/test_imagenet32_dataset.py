import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from emperor.datasets.image.classification import ImageNet32
from support.dataset_metadata import write_imagenet32_fixture


class ImageNet32DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_imagenet32_fixture(self.root)

    def test_fit_uses_all_training_batches_and_the_published_validation_split(
        self,
    ) -> None:
        data = ImageNet32(batch_size=3, seed=0, root=self.root, num_workers=0)
        data.setup("fit")

        train_loader = data.train_dataloader()
        val_loader = data.val_dataloader()
        self.assertEqual(len(train_loader.dataset), 20)
        self.assertEqual({label for _, label in train_loader.dataset}, set(range(20)))
        self.assertIsInstance(train_loader.sampler, RandomSampler)
        self.assertIsInstance(val_loader.sampler, SequentialSampler)
        self.assertTrue(train_loader.drop_last)
        self.assertFalse(val_loader.drop_last)

        images, labels = next(iter(val_loader))
        self.assertEqual(images.shape, (2, 3, 32, 32))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.long)
        self.assertEqual(labels.tolist(), [999, 0])
        torch.testing.assert_close(
            images[0, :, 1, 2], torch.tensor([31, 127, 255]) / 255
        )
        torch.testing.assert_close(images[1, :, 2, 1], torch.tensor([4, 8, 16]) / 255)
        self.assertEqual(images[0, :, 2, 1].count_nonzero().item(), 0)
        self.assertEqual(data.resolved_metadata.num_classes, 1000)
        self.assertEqual(data.resolved_metadata.flattened_input_dim, 3072)

    def test_validation_rejects_malformed_local_batches(self) -> None:
        pixels = np.zeros((1, 3072), dtype=np.uint8)
        cases = (
            ([], "data and labels"),
            ({"data": pixels}, "data and labels"),
            ({"data": pixels[:, :-1], "labels": [1]}, "uint8"),
            ({"data": pixels.astype(np.float32), "labels": [1]}, "uint8"),
            ({"data": pixels, "labels": [1001]}, "class label"),
            ({"data": pixels, "labels": [0]}, "class label"),
            ({"data": pixels, "labels": [1, 2]}, "class label"),
            ({"data": pixels, "labels": [1.5]}, "class label"),
        )
        data = ImageNet32(root=self.root, num_workers=0)
        self.assertEqual(data._text_labels([0, 999]), ["0", "999"])
        for index, (batch, message) in enumerate(cases):
            with self.subTest(case=index):
                (self.root / "imagenet32" / "val_data").write_bytes(pickle.dumps(batch))
                with self.assertRaisesRegex(ValueError, message):
                    data.setup("validate")
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    data.val_dataloader()

    def test_validation_can_run_without_any_training_files(self) -> None:
        for path in (self.root / "imagenet32").glob("train_data_batch_*"):
            path.unlink()
        data = ImageNet32(root=self.root, num_workers=0)
        data.setup("validate")

        _, labels = next(iter(data.val_dataloader()))
        self.assertEqual(labels.tolist(), [999, 0])
        with self.assertRaisesRegex(FileNotFoundError, "train_data_batch_10"):
            data.setup("fit")
        with self.assertRaisesRegex(NotImplementedError, "test"):
            data.setup("test")
