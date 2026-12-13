import tempfile
import unittest
from unittest.mock import call, patch

from datasets import Dataset

from emperor.datasets.text.bert_pretraining import WikiText103BertHierarchical
from emperor.datasets.text.language_modeling import WikiText103Hierarchical
from emperor.datasets.text.language_modeling._wiki_text_103_hierarchical import (
    _articles,
)


class WikiTextHierarchicalTests(unittest.TestCase):
    def test_zero_records_keep_loaders_empty(self):
        for adapter, rows in (
            (WikiText103Hierarchical, []),
            (WikiText103BertHierarchical, []),
            (WikiText103BertHierarchical, ["", " = Heading = ", "   "]),
            (WikiText103BertHierarchical, ["One sentence."]),
        ):
            with (
                self.subTest(adapter=adapter.__name__, rows=rows),
                tempfile.TemporaryDirectory() as root,
                patch(
                    "datasets.load_dataset",
                    return_value=Dataset.from_dict({"text": rows}),
                ),
            ):
                data = adapter(root=root, batch_size=4, num_workers=0, seed=7)
                data.setup()
                for loader in (
                    data.train_dataloader(),
                    data.val_dataloader(),
                    data.test_dataloader(),
                ):
                    self.assertEqual(len(loader), 0)
                    self.assertEqual(list(loader), [])

    def test_invalid_arrow_source_propagates_provider_error(self):
        source = Dataset.from_dict({"text": ["a sentence"]})
        with (
            patch("datasets.load_dataset", return_value=source),
            patch.object(
                Dataset, "from_generator", side_effect=ValueError("broken schema")
            ),
            self.assertRaisesRegex(ValueError, "broken schema"),
        ):
            WikiText103Hierarchical().setup("test")

    def test_invalid_dimensions_precede_loading_raw_text(self):
        for name in ("batch_size", "sequence_length"):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                WikiText103Hierarchical(**{name: 0})
        self.assertEqual(list(_articles([])), [])

    def test_requires_an_arrow_fingerprint_for_disk_caching(self):
        with patch("datasets.load_dataset", return_value=[{"text": "No cache key"}]):
            with self.assertRaisesRegex(ValueError, "Arrow fingerprint"):
                WikiText103Hierarchical().setup("validate")

    def test_raw_validation_and_test_keep_short_windows(self):
        source = Dataset.from_dict({"text": ["A word."]})
        with (
            tempfile.TemporaryDirectory() as root,
            patch("datasets.load_dataset", return_value=source) as load_dataset,
        ):
            data = WikiText103Hierarchical(
                root=root, batch_size=8, num_workers=0, seed=0
            )
            data.prepare_data()
            data.setup("validate")
            data.setup("test")
            self.assertEqual(
                load_dataset.call_args_list,
                [
                    call(
                        "Salesforce/wikitext",
                        "wikitext-103-raw-v1",
                        split=split,
                        cache_dir=root,
                    )
                    for split in ("train", "validation", "test", "validation", "test")
                ],
            )
            self.assertFalse(hasattr(data, "train"))
            self.assertEqual(next(iter(data.val_dataloader())).byte_count, 7)
            self.assertEqual(next(iter(data.test_dataloader())).byte_count, 7)

    def test_articles_subsections_splits_and_disk_cache(self):
        rows = [
            "\n",
            " = First = \n",
            "Café 😀\n",
            " = = Details = = \n",
            "Ab\x00cd\n",
            " = Second = \n",
            "Last",
        ]
        source = Dataset.from_dict({"text": rows})

        class LocalWikiText(WikiText103Hierarchical):
            def _dataset(self, split):
                return source

        with tempfile.TemporaryDirectory() as root:
            data = LocalWikiText(
                root=root,
                batch_size=2,
                sequence_length=3,
                max_token_bytes=8,
                num_workers=0,
            )
            data.setup("fit")
            examples = list(data.train)
            restored = "".join(
                target
                for row in examples
                for target in row["target_texts"]
                if target is not None
            )
            self.assertEqual(restored, "".join(rows))
            self.assertEqual(sum(sum(row["bos_mask"]) for row in examples), 2)
            self.assertEqual(
                sum(
                    target is None for row in examples for target in row["target_texts"]
                ),
                2,
            )
            self.assertTrue(data.train.cache_files)
            self.assertNotEqual(data.train.cache_files, data.val.cache_files)
            again = LocalWikiText(
                root=root, sequence_length=3, max_token_bytes=8, num_workers=0
            )
            again.setup("fit")
            self.assertEqual(data.train.cache_files, again.train.cache_files)
            batch = next(iter(data.val_dataloader()))
            self.assertGreater(batch.byte_count, 0)
            self.assertFalse(hasattr(data, "vocab"))
