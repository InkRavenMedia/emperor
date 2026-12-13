from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import RandomSampler, SequentialSampler

from emperor.datasets.text.masked_language_modeling._datasets import (
    PennTreebankMaskedLanguageModeling,
    WikiText2MaskedLanguageModeling,
    WikiText103MaskedLanguageModeling,
)


@contextmanager
def _local_corpus(adapter):
    with tempfile.TemporaryDirectory() as root:
        pattern = (
            "ptb.{}.txt"
            if adapter is PennTreebankMaskedLanguageModeling
            else "wiki.{}.tokens"
        )
        for split, text in (
            ("train", "zero one two three four five"),
            ("valid", "one two three unseen"),
            ("test", "two three four five"),
        ):
            Path(root, pattern.format(split)).write_text(text + "\n", encoding="utf-8")
        with patch.object(
            adapter.torchtext_dataset, "download", return_value=root
        ) as download:
            yield download


class MaskedLanguageModelingDatasetTests(unittest.TestCase):
    dataset_types = (
        PennTreebankMaskedLanguageModeling,
        WikiText2MaskedLanguageModeling,
        WikiText103MaskedLanguageModeling,
    )

    def test_unused_state_does_not_consume_or_freeze_seed(self):
        data = PennTreebankMaskedLanguageModeling(num_workers=0)
        rng = torch.random.get_rng_state()
        self.assertEqual(data.state_dict(), {})
        data.load_state_dict({})
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        data.seed = 0
        with _local_corpus(PennTreebankMaskedLanguageModeling):
            data.setup("fit")
        self.assertEqual(data.train_dataloader().generator.initial_seed(), 0)

    def test_stage_streams_replay_after_checkpoint_and_restore_in_place(self):
        for seed in (None, 0, 7):
            with (
                self.subTest(seed=seed),
                _local_corpus(PennTreebankMaskedLanguageModeling),
                torch.random.fork_rng(devices=[]),
            ):

                def ready(seed):
                    torch.manual_seed(7)
                    data = PennTreebankMaskedLanguageModeling(
                        batch_size=2,
                        sequence_length=5,
                        num_workers=0,
                        seed=seed,
                        mlm_probability=0.5,
                    )
                    data.setup()
                    return data

                first = ready(seed)
                expected = next(iter(first.val_dataloader()))
                second = ready(seed)
                next(iter(second.train_dataloader()))
                next(iter(second.test_dataloader()))
                torch.testing.assert_close(
                    next(iter(second.val_dataloader())), expected
                )
                checkpoint = second.state_dict()
                following = next(iter(second.val_dataloader()))
                before_setup = PennTreebankMaskedLanguageModeling(
                    batch_size=2, sequence_length=5, num_workers=0, mlm_probability=0.5
                )
                rng = torch.random.get_rng_state()
                before_setup.load_state_dict(checkpoint)
                torch.testing.assert_close(torch.random.get_rng_state(), rng)
                before_setup.setup("validate")
                torch.testing.assert_close(
                    next(iter(before_setup.val_dataloader())), following
                )

                resumed = ready(seed)
                loader = resumed.val_dataloader()
                resumed.load_state_dict(checkpoint)
                torch.testing.assert_close(next(iter(loader)), following)

    def test_empty_training_integer_probability_and_remainders(self):
        for probability in (0, 1):
            with _local_corpus(PennTreebankMaskedLanguageModeling) as download:
                Path(download.return_value, "ptb.train.txt").write_text("")
                data = PennTreebankMaskedLanguageModeling(
                    num_workers=0, sequence_length=5, mlm_probability=probability
                )
                data.setup()
                self.assertEqual(list(data.train_dataloader()), [])
                self.assertEqual(len(next(iter(data.val_dataloader()))[0]), 2)
                self.assertEqual(len(next(iter(data.test_dataloader()))[0]), 2)
                data.drop_last = True
                self.assertEqual(list(data.val_dataloader()), [])
        for kwargs in (
            {"batch_size": 0},
            {"sequence_length": 2},
            {"mlm_probability": -1},
        ):
            with self.assertRaises(ValueError):
                PennTreebankMaskedLanguageModeling(**kwargs)

    def test_prepare_all_stages_and_loader_schema_are_consistent(self) -> None:
        for dataset_type in self.dataset_types:
            with (
                self.subTest(dataset=dataset_type.__name__),
                torch.random.fork_rng(devices=[]),
            ):
                torch.manual_seed(0)
                with _local_corpus(dataset_type) as download:
                    dataset = dataset_type(
                        batch_size=2,
                        sequence_length=5,
                        mlm_probability=1.0,
                        num_workers=0,
                        drop_last=False,
                    )
                    dataset.prepare_data()
                    download.assert_called_once_with(dataset.root)
                    dataset.setup()
                    self.assertEqual(
                        dataset.vocab["unseen"], dataset.special_token_ids.unk
                    )
                    self.assertNotIn("unseen", dataset.vocab.get_stoi())

                download.assert_called()
                self.assertEqual(len(dataset.train), 2)
                self.assertEqual(len(dataset.val), 2)
                self.assertEqual(len(dataset.test), 2)
                self.assertIsInstance(dataset.train_dataloader().sampler, RandomSampler)
                self.assertIsInstance(
                    dataset.val_dataloader().sampler,
                    SequentialSampler,
                )
                self.assertIsInstance(
                    dataset.test_dataloader().sampler,
                    SequentialSampler,
                )

                for loader in (
                    dataset.train_dataloader(),
                    dataset.val_dataloader(),
                    dataset.test_dataloader(),
                ):
                    input_ids, labels, attention_mask = next(iter(loader))
                    self.assertEqual(input_ids.shape, torch.Size([2, 5]))
                    self.assertEqual(labels.shape, torch.Size([2, 5]))
                    self.assertEqual(attention_mask.shape, torch.Size([2, 5]))
                    self.assertEqual(input_ids.dtype, torch.long)
                    self.assertEqual(labels.dtype, torch.long)
                    self.assertEqual(attention_mask.dtype, torch.long)

                self.assertEqual(
                    dataset.resolved_metadata.vocab_size,
                    len(dataset.vocab),
                )
                self.assertEqual(
                    dataset.resolved_metadata.num_classes,
                    len(dataset.vocab),
                )
                self.assertEqual(
                    dataset.bert_special_token_ids(),
                    dataset.special_token_ids,
                )

    def test_dataset_build_requires_vocabulary_and_source_errors_propagate(
        self,
    ) -> None:
        for dataset_type in self.dataset_types:
            with self.subTest(dataset=dataset_type.__name__):
                dataset = dataset_type(sequence_length=5, num_workers=0)
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Vocabulary must be built before the dataset",
                ):
                    dataset._build_dataset(("alpha beta",))

                with (
                    patch.object(
                        dataset_type.torchtext_dataset,
                        "download",
                        side_effect=RuntimeError("train unavailable"),
                    ),
                    self.assertRaisesRegex(RuntimeError, "train unavailable"),
                ):
                    dataset.prepare_data()

    def test_loader_requires_collator_and_special_ids_autobuild_once(self) -> None:
        for dataset_type in self.dataset_types:
            with self.subTest(dataset=dataset_type.__name__):
                with _local_corpus(dataset_type) as download:
                    dataset = dataset_type(
                        batch_size=2,
                        sequence_length=5,
                        num_workers=0,
                        drop_last=False,
                    )
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Vocabulary must be built before creating loaders",
                    ):
                        dataset._dataloader(
                            torch.utils.data.TensorDataset(
                                torch.empty((0, 5), dtype=torch.long)
                            ),
                            dataset._randomness.valid,
                            train=False,
                        )

                    token_ids = dataset.bert_special_token_ids()
                    vocabulary = dataset.vocab
                    dataset.setup("validate")
                    collator = dataset.val_dataloader().collate_fn
                    dataset.setup("test")

                download.assert_called()
                self.assertEqual(token_ids, dataset.special_token_ids)
                self.assertEqual(dataset._text_labels([0, 1]), ["[PAD]", "[UNK]"])
                self.assertIs(dataset.vocab, vocabulary)
                self.assertIs(dataset.val_dataloader().collate_fn, collator)
                self.assertEqual(len(dataset.val), 2)
                self.assertEqual(len(dataset.test), 2)
                self.assertEqual(len(dataset.test_dataloader()), 1)


if __name__ == "__main__":
    unittest.main()
