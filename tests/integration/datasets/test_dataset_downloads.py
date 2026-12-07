from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from emperor.datasets.image.classification import ImageNet32
from emperor.datasets.text.language_modeling import OpenWebText
from emperor.experiments import ExperimentTask
from support.dataset_metadata import DATASET_TASKS

RUN_DOWNLOAD_TESTS = os.environ.get("EMPEROR_RUN_DATASET_DOWNLOAD_TESTS") == "1"
RUN_LARGE_DOWNLOAD_TESTS = (
    os.environ.get("EMPEROR_RUN_LARGE_DATASET_DOWNLOAD_TESTS") == "1"
)


@unittest.skipUnless(
    RUN_DOWNLOAD_TESTS,
    "set EMPEROR_RUN_DATASET_DOWNLOAD_TESTS=1 for real dataset downloads",
)
class DatasetDownloadIntegrationTests(unittest.TestCase):
    def test_every_declared_dataset_prepares_from_its_real_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="emperor-datasets-") as temporary:
            root = Path(temporary)
            for dataset_type, task in DATASET_TASKS.items():
                with self.subTest(dataset=dataset_type.__name__, task=task.name):
                    if dataset_type is ImageNet32:
                        self.skipTest("ImageNet-32 requires manually extracted files")
                    if dataset_type is OpenWebText and not RUN_LARGE_DOWNLOAD_TESTS:
                        self.skipTest(
                            "set EMPEROR_RUN_LARGE_DATASET_DOWNLOAD_TESTS=1 "
                            "to download OpenWebText"
                        )
                    dataset = self._dataset(dataset_type, task, root)
                    dataset.prepare_data()

    def _dataset(self, dataset_type: type, task: ExperimentTask, root: Path):
        kwargs = {"batch_size": 2, "seed": 17}
        if task in {
            ExperimentTask.BERT_PRETRAINING,
            ExperimentTask.CAUSAL_LANGUAGE_MODELING,
        }:
            kwargs.update(root=str(root), num_workers=0)
        elif task == ExperimentTask.TEXT_TRANSLATION:
            kwargs.update(root=root, num_workers=0)
        dataset = dataset_type(**kwargs)
        if task in {
            ExperimentTask.IMAGE_CLASSIFICATION,
            ExperimentTask.JOINT_IMAGE_CLASSIFICATION,
            ExperimentTask.MIXED_IMAGE_CLASSIFICATION,
            ExperimentTask.MASKED_IMAGE_PRETRAINING,
        }:
            dataset.root = str(root)
            dataset.num_workers = 0
        return dataset


if __name__ == "__main__":
    unittest.main()
