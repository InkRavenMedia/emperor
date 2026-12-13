import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.utils.data import RandomSampler, SequentialSampler

import emperor.datasets.text.language_modeling._penn_treebank as penn_module
from emperor.datasets.text.language_modeling import (
    OpenWebText,
    PennTreebank,
    WikiText2,
    WikiText103,
)
from emperor.experiments import (
    ExperimentTask,
    experiment_task_name,
)


class _InMemoryCorpusMixin:
    corpus = {
        "train": ["zero one two three four five six"],
        "valid": ["one two three four"],
        "test": ["two three four five"],
    }

    def __init__(self, *args, **kwargs):
        self.requested_splits = []
        super().__init__(*args, **kwargs)

    def _dataset(self, split: str):
        self.requested_splits.append(split)
        return iter(self.corpus[split])

    def prepare_data(self) -> None:
        for split in ("train", "valid", "test"):
            next(iter(self._dataset(split)), None)


class InMemoryWikiText2(_InMemoryCorpusMixin, WikiText2):
    pass


class InMemoryPennTreebank(_InMemoryCorpusMixin, PennTreebank):
    pass


class InMemoryWikiText103(_InMemoryCorpusMixin, WikiText103):
    pass


class InMemoryOpenWebText(_InMemoryCorpusMixin, OpenWebText):
    pass


class TestCausalLanguageModelingDatasets(unittest.TestCase):
    def dataset_types(self):
        return (
            InMemoryWikiText2,
            InMemoryPennTreebank,
            InMemoryWikiText103,
            InMemoryOpenWebText,
        )

    def test_invalid_batch_and_sequence_lengths_are_rejected(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__, field="batch_size"):
                with self.assertRaises(ValueError):
                    dataset_type(batch_size=0)
            with self.subTest(
                dataset=dataset_type.__name__,
                field="sequence_length",
            ):
                with self.assertRaises(ValueError):
                    dataset_type(sequence_length=0)

    def test_prepare_data_requests_all_three_corpus_splits(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                dataset = dataset_type(num_workers=0)
                dataset.prepare_data()
                self.assertEqual(dataset.requested_splits, ["train", "valid", "test"])

    def test_task_identity_uses_the_public_cli_name(self):
        self.assertEqual(
            experiment_task_name(ExperimentTask.CAUSAL_LANGUAGE_MODELING),
            "causal-language-modeling",
        )

    def test_setup_builds_train_validation_and_test_splits(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                dataset = dataset_type(
                    batch_size=1,
                    sequence_length=3,
                    num_workers=0,
                    drop_last=False,
                )
                dataset.setup("fit")
                self.assertEqual(len(dataset.train), 2)
                self.assertEqual(len(dataset.val), 1)
                dataset.setup("test")
                self.assertEqual(len(dataset.test), 1)
                inputs, targets = next(iter(dataset.test_dataloader()))
                self.assertEqual(tuple(inputs.shape), (1, 3))
                self.assertEqual(tuple(targets.shape), (1, 3))

    def test_validation_retains_partial_batch_unless_explicitly_dropped(self):
        for cls in self.dataset_types():
            for options, counts in [
                ({}, (0, 1, 1)),
                ({"drop_last": True}, (0, 0, 0)),
                ({"drop_last": False}, (1, 1, 1)),
            ]:
                with self.subTest(adapter=cls.__name__, options=options):
                    data = cls(
                        batch_size=3,
                        sequence_length=3,
                        num_workers=0,
                        seed=0,
                        **options,
                    )
                    data.setup()
                    self.assertEqual(
                        tuple(
                            map(
                                len,
                                (
                                    data.train_dataloader(),
                                    data.val_dataloader(),
                                    data.test_dataloader(),
                                ),
                            )
                        ),
                        counts,
                    )

    def test_short_corpus_has_an_empty_loader_even_when_shuffling(self):
        data = InMemoryWikiText2(sequence_length=100, num_workers=0)
        data.setup("fit")
        self.assertEqual(list(data.train_dataloader()), [])
        self.assertEqual(list(data.val_dataloader()), [])

    def test_setup_without_stage_prepares_every_split(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                dataset = dataset_type(sequence_length=3, num_workers=0)
                dataset.setup()
                self.assertEqual(len(dataset.train), 2)
                self.assertEqual(len(dataset.val), 1)
                self.assertEqual(len(dataset.test), 1)

    def test_penn_treebank_reuses_pinned_splits_after_download(self):
        source = penn_module.PennTreebankSource
        with TemporaryDirectory() as root:
            for split, text in (
                ("train", "One Two\nTHREE"),
                ("valid", "One Four"),
                ("test", "Two"),
            ):
                Path(root, f"ptb.{split}.txt").write_text(text, encoding="utf-8")
            with (
                patch.object(source, "download", return_value=root) as download,
                patch.object(source, "splits", wraps=source.splits) as reader,
            ):
                data = PennTreebank(
                    root=root, batch_size=1, sequence_length=2, num_workers=0
                )
                data.prepare_data()
                download.assert_called_once_with(root)
                reader.assert_not_called()
                data.setup()
                self.assertEqual(
                    list(data._dataset("train")),
                    ["one", "two", "<eos>", "three", "<eos>"],
                )
                reader.assert_called_once()
                inputs, targets = next(iter(data.val_dataloader()))
                self.assertEqual(data.decode_batch(inputs), ["one <unk>"])
                self.assertEqual(data.decode_batch(targets), ["<unk> <eos>"])
                self.assertEqual(data.encode_text("THREE unknown"), [3, 0])

    def test_row_providers_request_the_literal_split(self):
        for dataset_type, expected in (
            (WikiText2, "validation"),
            (WikiText103, "validation"),
            (OpenWebText, "train[98%:99%]"),
        ):
            with (
                self.subTest(dataset=dataset_type.__name__),
                patch(
                    "datasets.load_dataset", return_value=[{"text": "one two"}]
                ) as load,
            ):
                data = dataset_type(root="offline-root", num_workers=0)
                self.assertEqual(tuple(data._dataset("valid")), ("one two",))
                self.assertEqual(
                    load.call_args.kwargs,
                    {"cache_dir": "offline-root", "split": expected},
                )

    def test_wikitext_providers_use_the_maintained_hugging_face_source(self):
        cases = (
            (WikiText2, "wikitext-2-v1"),
            (WikiText103, "wikitext-103-v1"),
        )
        for adapter, config_name in cases:
            with self.subTest(config=config_name):
                with patch(
                    "datasets.load_dataset",
                    return_value=({"text": "one two"}, {"text": "three four"}),
                ) as loader:
                    text_units = tuple(adapter(root="cache-root")._dataset("valid"))

                self.assertEqual(text_units, ("one two", "three four"))
                loader.assert_called_once_with(
                    "Salesforce/wikitext",
                    config_name,
                    split="validation",
                    cache_dir="cache-root",
                )

    def test_open_web_text_provider_uses_disjoint_slices_of_the_train_split(self):
        instructions = {
            "train": "train[:98%]",
            "valid": "train[98%:99%]",
            "test": "train[99%:]",
        }
        for split, instruction in instructions.items():
            with self.subTest(split=split):
                with patch(
                    "datasets.load_dataset",
                    return_value=({"text": "one two"}, {"text": "three four"}),
                ) as loader:
                    text_units = tuple(OpenWebText(root="cache-root")._dataset(split))

                self.assertEqual(text_units, ("one two", "three four"))
                loader.assert_called_once_with(
                    "Skylion007/openwebtext",
                    split=instruction,
                    cache_dir="cache-root",
                )

        with self.assertRaisesRegex(ValueError, "Unsupported OpenWebText split"):
            OpenWebText(root="cache-root")._dataset("validation")

    def test_open_web_text_prepare_data_materializes_each_cached_slice(self):
        with patch("datasets.load_dataset", return_value=[{"text": "example"}]) as load:
            OpenWebText(root="cache-root", num_workers=0).prepare_data()
        self.assertEqual(
            [call.kwargs for call in load.call_args_list],
            [
                {"cache_dir": "cache-root", "split": instruction}
                for instruction in ("train[:98%]", "train[98%:99%]", "train[99%:]")
            ],
        )

    def test_open_web_text_vocabulary_is_bounded_to_its_catalog_size(self):
        self.assertEqual(OpenWebText._vocabulary_limit, OpenWebText.vocab_size)
        with patch.object(InMemoryOpenWebText, "_vocabulary_limit", 4):
            data = InMemoryOpenWebText()
            data.encode_text("one")
            vocabulary = data.vocab
        self.assertEqual(len(vocabulary), 4)
        self.assertEqual(vocabulary["not-in-vocabulary"], vocabulary["<unk>"])

    def test_validation_preconditions_and_encode_autobuild_are_exact(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                fresh = dataset_type(sequence_length=3, num_workers=0)
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Vocabulary must be built before the dataset",
                ):
                    fresh._build_dataset(iter(("one two",)))
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Vocabulary must be built before decoding IDs",
                ):
                    fresh._text_labels([0])

                self.assertEqual(fresh.encode_text("one two three"), [3, 6, 5])
                vocabulary = fresh.vocab
                self.assertEqual(fresh.encode_text("unknown one"), [0, 3])
                self.assertIs(fresh.vocab, vocabulary)

                validating = dataset_type(sequence_length=3, num_workers=0)
                validating.setup("validate")
                self.assertEqual(validating.requested_splits, ["train", "valid"])
                self.assertEqual(len(validating.val), 1)

    def test_seeded_training_and_validation_loader_order_is_literal(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                data = dataset_type(
                    batch_size=2,
                    sequence_length=1,
                    num_workers=0,
                    drop_last=False,
                    seed=7,
                )
                literal_dataset = torch.utils.data.TensorDataset(torch.arange(4))
                data.train = literal_dataset
                data.val = literal_dataset

                training_loader = data.get_dataloader(train=True)
                validation_loader = data.get_dataloader(train=False)
                training_order = [
                    value for batch in training_loader for value in batch[0].tolist()
                ]
                validation_order = [
                    value for batch in validation_loader for value in batch[0].tolist()
                ]

                self.assertEqual(training_order, [1, 3, 0, 2])
                self.assertEqual(validation_order, [0, 1, 2, 3])
                self.assertIsInstance(training_loader.sampler, RandomSampler)
                self.assertIsInstance(validation_loader.sampler, SequentialSampler)
                self.assertFalse(training_loader.drop_last)
                self.assertFalse(validation_loader.drop_last)

    def test_windows_are_shifted_by_exactly_one_token(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                dataset = dataset_type(sequence_length=3, num_workers=0)
                dataset._build_vocab()
                token_dataset = dataset._build_dataset(iter(dataset.corpus["train"]))
                inputs, targets = token_dataset.tensors

                torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])
                self.assertEqual(int(targets[0, -1]), int(inputs[1, 0]))

    def test_short_corpora_produce_empty_rank_two_tensors(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                dataset = dataset_type(sequence_length=8, num_workers=0)
                dataset._build_vocab()
                token_dataset = dataset._build_dataset(iter(["one two"]))
                inputs, targets = token_dataset.tensors
                self.assertEqual(tuple(inputs.shape), (0, 8))
                self.assertEqual(tuple(targets.shape), (0, 8))

    def test_vocabulary_helpers_round_trip_known_tokens(self):
        for dataset_type in self.dataset_types():
            with self.subTest(dataset=dataset_type.__name__):
                dataset = dataset_type(num_workers=0)
                token_ids = dataset.encode_text("one two three")
                self.assertEqual(dataset.decode_ids(token_ids), "one two three")
                self.assertEqual(
                    dataset.decode_batch([token_ids, token_ids]),
                    ["one two three", "one two three"],
                )


if __name__ == "__main__":
    unittest.main()
