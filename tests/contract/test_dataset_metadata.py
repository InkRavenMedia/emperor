from __future__ import annotations

import tempfile
import unittest
from collections import defaultdict
from dataclasses import asdict
from inspect import signature
from pathlib import Path

import torch

from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_COUNT,
    STL10,
    JointImageBatch,
    MixedImageClassificationExtended,
    MixedImagePretrainingExtended,
)
from emperor.datasets.text.bert_pretraining import (
    BertMaskedWordBatch,
    PennTreebankBertPretraining,
    WikiText2BertPretraining,
)
from emperor.datasets.text.language_modeling import (
    OpenWebText,
    PennTreebank,
    WikiText2,
    WikiText103,
)
from emperor.embedding.hierarchical.decoder import END_OF_DOCUMENT, END_OF_TOKEN
from emperor.experiments import ExperimentTask
from emperor.transformer.hierarchical import HierarchicalLanguageModelBatch
from models.catalog import discover_model_packages
from support.dataset_metadata import DATASET_TASKS, offline_dataset_metadata

SEED = 17
BATCH_SIZE = 2


def declared_dataset_tasks() -> dict[type, set[ExperimentTask]]:
    tasks_by_dataset: dict[type, set[ExperimentTask]] = defaultdict(set)
    for package in discover_model_packages():
        for task, dataset_types in package.dataset_metadata.items():
            for dataset_type in dataset_types:
                tasks_by_dataset[dataset_type].add(task)
    return dict(tasks_by_dataset)


class DatasetMetadataContractTests(unittest.TestCase):
    def test_a_setup_does_not_mutate_dataset_class_metadata(self) -> None:
        metadata_names = ("vocab_size", "flattened_input_dim", "num_classes")
        for dataset_type in (PennTreebank, WikiText2, WikiText103, OpenWebText):
            with self.subTest(dataset=dataset_type.__name__):
                expected = {
                    name: getattr(dataset_type, name) for name in metadata_names
                }
                with tempfile.TemporaryDirectory() as temporary_directory:
                    with offline_dataset_metadata(
                        dataset_type,
                        Path(temporary_directory),
                        seed=SEED,
                    ) as dataset:
                        dataset.prepare_data()
                        dataset.setup("fit")
                        actual = {
                            name: getattr(dataset_type, name) for name in metadata_names
                        }
                        self.assertEqual(actual, expected)

    def test_every_declared_dataset_seed_is_optional_by_default(self) -> None:
        for dataset_type in DATASET_TASKS:
            with self.subTest(dataset=dataset_type.__name__):
                seed_parameter = signature(dataset_type).parameters["seed"]
                self.assertIsNone(seed_parameter.default)

                with tempfile.TemporaryDirectory() as temporary_directory:
                    with offline_dataset_metadata(
                        dataset_type,
                        Path(temporary_directory),
                        seed=None,
                    ) as dataset:
                        self.assertIsNone(dataset.seed)
                        dataset.prepare_data()
                        dataset.setup("fit")
                        generator = dataset.train_dataloader().generator
                        if dataset_type in (
                            PennTreebankBertPretraining,
                            WikiText2BertPretraining,
                        ):
                            self.assertIsNotNone(generator)
                            self.assertIs(
                                generator, dataset.train_dataloader().generator
                            )
                            self.assertIsNot(
                                generator, dataset.val_dataloader().generator
                            )
                        else:
                            self.assertIsNone(generator)

    def test_every_declared_dataset_treats_zero_as_an_explicit_seed(self) -> None:
        for dataset_type in DATASET_TASKS:
            with self.subTest(dataset=dataset_type.__name__):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    with offline_dataset_metadata(
                        dataset_type,
                        Path(temporary_directory),
                        seed=0,
                    ) as dataset:
                        self.assertEqual(dataset.seed, 0)
                        dataset.prepare_data()
                        dataset.setup("fit")
                        generator = dataset.train_dataloader().generator
                        self.assertIsNotNone(generator)
                        self.assertEqual(generator.initial_seed(), 0)

    def test_every_declared_dataset_has_compatible_tasks_and_an_offline_fixture(
        self,
    ) -> None:
        actual = declared_dataset_tasks()
        expected = {
            dataset_type: {task} for dataset_type, task in DATASET_TASKS.items()
        }
        for dataset_type, task in DATASET_TASKS.items():
            if dataset_type in (STL10, MixedImageClassificationExtended):
                continue
            if task in (
                ExperimentTask.IMAGE_CLASSIFICATION,
                ExperimentTask.JOINT_IMAGE_CLASSIFICATION,
                ExperimentTask.MIXED_IMAGE_CLASSIFICATION,
            ):
                expected[dataset_type].add(ExperimentTask.MASKED_IMAGE_PRETRAINING)
        expected[MixedImagePretrainingExtended].add(
            ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
        )

        self.assertEqual(actual, expected)

    def test_every_declared_dataset_has_deterministic_one_batch_semantics(
        self,
    ) -> None:
        dataset_tasks = declared_dataset_tasks()
        for dataset_type, task in DATASET_TASKS.items():
            with self.subTest(dataset=dataset_type.__name__, task=task.name):
                batches = []
                loader_seeds = []
                with tempfile.TemporaryDirectory() as temporary_directory:
                    root = Path(temporary_directory)
                    for run_index in range(2):
                        with offline_dataset_metadata(
                            dataset_type,
                            root / f"run-{run_index}",
                            seed=SEED,
                        ) as dataset:
                            self.assertEqual(dataset.seed, SEED)
                            dataset.prepare_data()
                            dataset.setup("fit")
                            loader = dataset.train_dataloader()
                            self.assertIsNotNone(loader.generator)
                            loader_seeds.append(loader.generator.initial_seed())
                            batches.append(next(iter(loader)))

                self.assertEqual(loader_seeds, [SEED, SEED])
                if isinstance(batches[0], HierarchicalLanguageModelBatch):
                    first, second = map(asdict, batches)
                    self.assertEqual(
                        first.pop("context_texts"), second.pop("context_texts")
                    )
                    torch.testing.assert_close(first, second)
                elif isinstance(batches[0], JointImageBatch):
                    self.assertEqual(batches[0].dataset_id, batches[1].dataset_id)
                    torch.testing.assert_close(batches[0].images, batches[1].images)
                    torch.testing.assert_close(batches[0].labels, batches[1].labels)
                elif isinstance(batches[0], BertMaskedWordBatch):
                    first, second = map(asdict, batches)
                    self.assertEqual(
                        first.pop("input_words"), second.pop("input_words")
                    )
                    torch.testing.assert_close(first, second)
                else:
                    self.assertEqual(len(batches[0]), len(batches[1]))
                    for first, second in zip(*batches, strict=True):
                        torch.testing.assert_close(first, second)

                for compatible_task in dataset_tasks[dataset_type]:
                    self._assert_batch_semantics(
                        compatible_task, dataset_type, batches[0]
                    )

    def _assert_batch_semantics(
        self,
        task: ExperimentTask,
        dataset_type: type,
        batch,
    ) -> None:
        if task == ExperimentTask.MASKED_IMAGE_PRETRAINING:
            images = batch[0]
            self.assertEqual(
                images.shape,
                (
                    BATCH_SIZE,
                    dataset_type.num_channels,
                    dataset_type.default_height,
                    dataset_type.default_width,
                ),
            )
            self.assertTrue(images.is_floating_point())
            self.assertTrue(torch.isfinite(images).all())
            return
        if task == ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION:
            images, sources, labels = batch
            self.assertEqual(images.shape, (BATCH_SIZE, 3, 32, 32))
            self.assertTrue(torch.isfinite(images).all())
            assert isinstance(sources, torch.Tensor)
            assert isinstance(labels, torch.Tensor)
            targets = MixedImagePretrainingExtended.class_targets(sources, labels)
            self.assertEqual(targets.shape, (BATCH_SIZE,))
            torch.testing.assert_close(targets == -1, sources == 6)
            self.assertTrue((targets < MIXED_IMAGE_CLASS_COUNT).all())
            return
        if task == ExperimentTask.MIXED_IMAGE_CLASSIFICATION:
            images, sources, labels = batch
            self.assertEqual(images.shape, (BATCH_SIZE, 3, 32, 32))
            self.assertEqual(sources.shape, labels.shape)
            class_counts = torch.tensor(
                [source.num_classes for source in dataset_type.sources.values()]
            )
            self.assertTrue(((sources >= 0) & (sources < len(class_counts))).all())
            self.assertTrue(((labels >= 0) & (labels < class_counts[sources])).all())
            return
        if task == ExperimentTask.JOINT_IMAGE_CLASSIFICATION:
            self.assertIsInstance(batch, JointImageBatch)
            self.assertEqual(batch.images.shape, (BATCH_SIZE, 3, 32, 32))
            source = dataset_type.sources[batch.dataset_id]
            self.assertTrue(
                torch.all((batch.labels >= 0) & (batch.labels < source.num_classes))
            )
            return
        if task == ExperimentTask.IMAGE_CLASSIFICATION:
            inputs, labels = batch
            self.assertEqual(inputs.dtype, torch.float32)
            self.assertEqual(labels.dtype, torch.long)
            self.assertEqual(inputs.ndim, 4)
            self.assertEqual(inputs.shape[0], BATCH_SIZE)
            self.assertEqual(inputs.shape[1], dataset_type.num_channels)
            self.assertEqual(labels.shape, torch.Size([BATCH_SIZE]))
            self.assertTrue(torch.isfinite(inputs).all())
            self.assertTrue(
                torch.all((labels >= 0) & (labels < dataset_type.num_classes))
            )
            return

        if task == ExperimentTask.CAUSAL_LANGUAGE_MODELING:
            if isinstance(batch, HierarchicalLanguageModelBatch):
                self.assertEqual(len(batch.context_texts), BATCH_SIZE)
                self.assertTrue(batch.bos_mask[:, 0].all())
                self.assertFalse(batch.bos_mask[:, 1:].any())
                labels = []
                for row, contexts in enumerate(batch.context_texts):
                    active = int(batch.attention_mask[row].sum())
                    self.assertEqual(contexts[0], "")
                    for index, token in enumerate(contexts[1:active]):
                        encoded = list(token.encode("utf-8"))
                        self.assertEqual(
                            batch.byte_lengths[row, index].item(), len(encoded)
                        )
                        self.assertEqual(
                            batch.byte_prefix_ids[row, index, : len(encoded)].tolist(),
                            encoded,
                        )
                        labels.extend((*encoded, END_OF_TOKEN))
                    labels.append(END_OF_DOCUMENT)
                self.assertEqual(batch.labels.tolist(), labels)
                self.assertEqual(batch.byte_count, int(batch.byte_lengths.sum()))
                return
            input_ids, labels = batch
            self.assertEqual(input_ids.dtype, torch.long)
            self.assertEqual(labels.dtype, torch.long)
            self.assertEqual(input_ids.shape, torch.Size([BATCH_SIZE, 4]))
            self.assertEqual(labels.shape, input_ids.shape)
            torch.testing.assert_close(input_ids[:, 1:], labels[:, :-1])
            return

        if task == ExperimentTask.BERT_PRETRAINING:
            if isinstance(batch, BertMaskedWordBatch):
                self.assertEqual(batch.attention_mask.shape, (BATCH_SIZE, 10))
                self.assertTrue(batch.attention_mask[batch.prediction_mask].all())
                self.assertEqual(
                    batch.byte_lengths.numel(), int(batch.prediction_mask.sum())
                )
                self.assertEqual(batch.next_sentence_labels.shape, (BATCH_SIZE,))
                return
            (
                input_ids,
                mlm_labels,
                attention_mask,
                token_type_ids,
                next_sentence_labels,
            ) = batch
            for tensor in batch:
                self.assertEqual(tensor.dtype, torch.long)
            expected_sequence_shape = torch.Size([BATCH_SIZE, 10])
            self.assertEqual(input_ids.shape, expected_sequence_shape)
            self.assertEqual(mlm_labels.shape, expected_sequence_shape)
            self.assertEqual(attention_mask.shape, expected_sequence_shape)
            self.assertEqual(token_type_ids.shape, expected_sequence_shape)
            self.assertEqual(next_sentence_labels.shape, torch.Size([BATCH_SIZE]))
            self.assertTrue(torch.all((attention_mask == 0) | (attention_mask == 1)))
            self.assertTrue(torch.all((token_type_ids == 0) | (token_type_ids == 1)))
            self.assertTrue(
                torch.all((next_sentence_labels == 0) | (next_sentence_labels == 1))
            )
            return

        if task == ExperimentTask.TEXT_TRANSLATION:
            source_ids, target_ids = batch
            self.assertEqual(source_ids.dtype, torch.long)
            self.assertEqual(target_ids.dtype, torch.long)
            self.assertEqual(source_ids.shape, torch.Size([BATCH_SIZE, 7]))
            self.assertEqual(target_ids.shape, torch.Size([BATCH_SIZE, 6]))
            self.assertTrue(torch.all(source_ids[:, 0] == 2))
            self.assertTrue(torch.all(target_ids[:, 0] == 2))
            self.assertTrue(torch.all((source_ids == 3).any(dim=1)))
            self.assertTrue(torch.all((target_ids == 3).any(dim=1)))
            return

        self.fail(f"Unhandled Experiment Task: {task!r}")


if __name__ == "__main__":
    unittest.main()
