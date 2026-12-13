import unittest

import torch

from emperor.datasets._vocabulary import build_vocabulary
from emperor.datasets.text._bert_vocabulary import (
    BERT_SPECIAL_TOKENS,
    BertSpecialTokenIds,
    get_bert_special_token_ids,
)
from emperor.datasets.text._masked_token_policy import MaskedTokenPolicy
from emperor.datasets.text.bert_pretraining._collation import BertPretrainingCollator
from emperor.datasets.text.masked_language_modeling._collation import (
    MaskedLanguageModelingCollator,
)
from emperor.datasets.text.masked_language_modeling._datasets import (
    PennTreebankMaskedLanguageModeling,
    WikiText2MaskedLanguageModeling,
    WikiText103MaskedLanguageModeling,
)
from emperor.datasets.text.masked_language_modeling._windows import (
    build_mlm_token_windows,
)


class FakeVocab:
    def __init__(self, token_to_index: dict[str, int]):
        self.token_to_index = token_to_index

    def get_stoi(self):
        return self.token_to_index


class TestBertVocabularyHelpers(unittest.TestCase):
    def preset(self) -> BertSpecialTokenIds:
        return BertSpecialTokenIds(pad=0, unk=1, cls=2, sep=3, mask=4)

    def test_get_bert_special_token_ids_reads_vocab_mapping(self):
        vocab = FakeVocab(
            {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "[MASK]": 4,
                "hello": 5,
            }
        )

        token_ids = get_bert_special_token_ids(vocab)

        self.assertEqual(token_ids, self.preset())

    def test_get_bert_special_token_ids_accepts_a_bare_mapping(self):
        token_ids = get_bert_special_token_ids(
            {token: index for index, token in enumerate(BERT_SPECIAL_TOKENS)}
        )

        self.assertEqual(token_ids, self.preset())

    def test_bert_vocabulary_uses_unk_for_unseen_tokens(self):
        vocab = build_vocabulary(
            [["hello"]], specials=BERT_SPECIAL_TOKENS, unknown_token="[UNK]"
        )
        token_ids = get_bert_special_token_ids(vocab)
        self.assertEqual(token_ids.unk, 1)
        self.assertEqual(vocab["unseen"], token_ids.unk)

    def test_missing_bert_special_token_raises_key_error(self):
        vocab = FakeVocab({"[PAD]": 0, "[UNK]": 1})

        with self.assertRaises(KeyError):
            get_bert_special_token_ids(vocab)


class TestMaskedLanguageModelingCollator(unittest.TestCase):
    def preset(self) -> BertSpecialTokenIds:
        return BertSpecialTokenIds(pad=0, unk=1, cls=2, sep=3, mask=4)

    def collator(
        self,
        mlm_probability: float = 1.0,
        mask_replace_probability: float = 1.0,
        random_replace_probability: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> MaskedLanguageModelingCollator:
        return MaskedLanguageModelingCollator(
            special_token_ids=self.preset(),
            vocab_size=12,
            mlm_probability=mlm_probability,
            mask_replace_probability=mask_replace_probability,
            random_replace_probability=random_replace_probability,
            generator=generator,
        )

    def test_special_tokens_are_excluded_from_masking(self):
        token_ids = self.preset()
        collator = self.collator()
        tokens = torch.tensor(
            [
                [
                    token_ids.cls,
                    5,
                    6,
                    token_ids.sep,
                    token_ids.pad,
                    token_ids.unk,
                    token_ids.mask,
                    7,
                ]
            ]
        )

        input_ids, labels, attention_mask = collator(tokens)

        torch.testing.assert_close(
            labels,
            torch.tensor([[-100, 5, 6, -100, -100, -100, -100, 7]]),
        )
        torch.testing.assert_close(
            input_ids,
            torch.tensor(
                [
                    [
                        token_ids.cls,
                        token_ids.mask,
                        token_ids.mask,
                        token_ids.sep,
                        token_ids.pad,
                        token_ids.unk,
                        token_ids.mask,
                        token_ids.mask,
                    ]
                ]
            ),
        )
        torch.testing.assert_close(
            attention_mask,
            torch.tensor([[1, 1, 1, 1, 0, 1, 1, 1]]),
        )

    def test_unmasked_labels_are_ignore_index(self):
        collator = self.collator(mlm_probability=1.0)
        tokens = torch.tensor([[5, 6, 7]])

        _, labels, _ = collator(tokens)

        self.assertTrue(torch.all(labels != -100))

        collator = self.collator(mlm_probability=0.0)
        _, labels, _ = collator(tokens)

        self.assertEqual((labels != -100).sum().item(), 1)
        self.assertEqual((labels == -100).sum().item(), 2)

    def test_labels_preserve_original_token_ids_at_masked_positions(self):
        collator = self.collator()
        tokens = torch.tensor([[5, 6, 7, 8]])

        input_ids, labels, _ = collator(tokens)

        torch.testing.assert_close(labels, tokens)
        self.assertTrue(torch.all(input_ids == self.preset().mask))

    def test_mask_replacement_is_deterministic_with_seed(self):
        tokens = torch.tensor([[5, 6, 7, 8, 9, 10]])
        first = self.collator(
            mlm_probability=0.5,
            generator=torch.Generator().manual_seed(7),
        )
        second = self.collator(
            mlm_probability=0.5,
            generator=torch.Generator().manual_seed(7),
        )

        first_input_ids, first_labels, first_attention_mask = first(tokens)
        second_input_ids, second_labels, second_attention_mask = second(tokens)

        torch.testing.assert_close(first_input_ids, second_input_ids)
        torch.testing.assert_close(first_labels, second_labels)
        torch.testing.assert_close(first_attention_mask, second_attention_mask)
        self.assertTrue(torch.any(first_labels != -100))
        self.assertTrue(
            torch.all(first_input_ids[first_labels != -100] == self.preset().mask)
        )

    def test_random_replacement_avoids_special_tokens(self):
        collator = self.collator(
            mlm_probability=1.0,
            mask_replace_probability=0.0,
            random_replace_probability=1.0,
            generator=torch.Generator().manual_seed(11),
        )
        tokens = torch.tensor([[5, 6, 7, 8]])

        input_ids, labels, _ = collator(tokens)

        self.assertTrue(torch.all(labels == tokens))
        self.assertTrue(torch.all(input_ids >= 5))

    def test_configurable_replacement_remainder_has_a_literal_seeded_result(self):
        collator = self.collator(
            mlm_probability=1.0,
            mask_replace_probability=0.3,
            random_replace_probability=0.3,
            generator=torch.Generator().manual_seed(0),
        )
        tokens = torch.tensor([[2, 5, 6, 7, 8, 9, 10, 11, 3, 0]])

        input_ids, labels, attention_mask = collator(tokens)

        torch.testing.assert_close(
            input_ids,
            torch.tensor([[2, 7, 4, 4, 4, 9, 10, 11, 3, 0]]),
        )
        torch.testing.assert_close(
            labels,
            torch.tensor([[-100, 5, 6, 7, 8, 9, 10, 11, -100, -100]]),
        )
        torch.testing.assert_close(
            attention_mask,
            torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 0]]),
        )

    def test_empty_random_token_pool_leaves_selected_token_unchanged(self):
        collator = MaskedLanguageModelingCollator(
            special_token_ids=self.preset(),
            vocab_size=5,
            mlm_probability=1.0,
            mask_replace_probability=0.0,
            random_replace_probability=1.0,
            generator=torch.Generator().manual_seed(0),
        )
        tokens = torch.tensor([[5]])

        input_ids, labels, attention_mask = collator(tokens)

        torch.testing.assert_close(input_ids, torch.tensor([[5]]))
        torch.testing.assert_close(labels, torch.tensor([[5]]))
        torch.testing.assert_close(attention_mask, torch.tensor([[1]]))

    def test_attention_mask_matches_pad_positions(self):
        token_ids = self.preset()
        collator = self.collator()
        tokens = torch.tensor([[5, token_ids.pad, 6, token_ids.pad]])

        _, _, attention_mask = collator(tokens)

        torch.testing.assert_close(attention_mask, torch.tensor([[1, 0, 1, 0]]))

    def test_at_least_one_token_is_masked_when_possible(self):
        collator = self.collator(mlm_probability=0.0)
        tokens = torch.tensor([[5, 6, 7]])

        input_ids, labels, _ = collator(tokens)

        masked_positions = labels != -100
        self.assertEqual(masked_positions.sum().item(), 1)
        self.assertTrue(torch.all(input_ids[masked_positions] == self.preset().mask))

    def test_special_only_batch_has_no_masked_labels(self):
        token_ids = self.preset()
        collator = self.collator(mlm_probability=1.0)
        tokens = torch.tensor(
            [
                [
                    token_ids.pad,
                    token_ids.unk,
                    token_ids.cls,
                    token_ids.sep,
                    token_ids.mask,
                ]
            ]
        )

        _, labels, _ = collator(tokens)

        self.assertTrue(torch.all(labels == -100))

    def test_rejects_invalid_probability_configuration(self):
        with self.assertRaisesRegex(
            ValueError,
            r"mask_replace_probability \+ random_replace_probability must be <= 1.0",
        ):
            self.collator(mask_replace_probability=0.8, random_replace_probability=0.3)

        for field in (
            "mlm_probability",
            "mask_replace_probability",
            "random_replace_probability",
        ):
            for value in (-0.1, 1.1):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"{field} must be between 0.0 and 1.0",
                    ):
                        MaskedLanguageModelingCollator(
                            special_token_ids=self.preset(),
                            vocab_size=12,
                            **{field: value},
                        )

    def test_rejects_vocab_without_non_special_range(self):
        with self.assertRaisesRegex(
            ValueError,
            "vocab_size must be greater than every BERT special token id",
        ):
            MaskedLanguageModelingCollator(
                special_token_ids=self.preset(),
                vocab_size=4,
            )

    def test_standalone_input_coercion_and_errors_remain_local(self):
        tokens = torch.tensor([5, 6, 7])
        for sample in (tokens, [tokens], [(tokens,)]):
            with self.subTest(sample_type=type(sample).__name__):
                input_ids, labels, attention_mask = self.collator()(sample)
                self.assertEqual(input_ids.shape, torch.Size([1, 3]))
                self.assertEqual(labels.shape, torch.Size([1, 3]))
                self.assertEqual(attention_mask.shape, torch.Size([1, 3]))

        with self.assertRaisesRegex(ValueError, "received no samples"):
            self.collator()([])
        with self.assertRaisesRegex(TypeError, "expects tensors"):
            self.collator()([[5, 6, 7]])
        with self.assertRaisesRegex(ValueError, "expects a 2D token tensor"):
            self.collator()(torch.ones((1, 2, 3), dtype=torch.long))

    def test_standalone_and_bert_callers_share_exact_rng_and_output_policy(self):
        token_ids = torch.tensor(
            [
                [2, 5, 6, 3, 0, 7],
                [2, 8, 9, 10, 3, 0],
            ]
        )
        standalone_generator = torch.Generator().manual_seed(19)
        bert_generator = torch.Generator().manual_seed(19)
        standalone = self.collator(
            mlm_probability=0.5,
            mask_replace_probability=0.6,
            random_replace_probability=0.2,
            generator=standalone_generator,
        )
        bert = BertPretrainingCollator(
            special_token_ids=self.preset(),
            vocab_size=12,
            mlm_probability=0.5,
            mask_replace_probability=0.6,
            random_replace_probability=0.2,
            generator=bert_generator,
        )
        bert_batch = [
            (row, torch.zeros_like(row), torch.tensor(index % 2))
            for index, row in enumerate(token_ids)
        ]

        self.assertIsInstance(standalone.masked_token_policy, MaskedTokenPolicy)
        self.assertIsInstance(bert.masked_token_policy, MaskedTokenPolicy)
        for _ in range(2):
            standalone_output = standalone(token_ids)
            bert_output = bert(bert_batch)

            for expected, actual in zip(
                standalone_output,
                bert_output[:3],
                strict=True,
            ):
                torch.testing.assert_close(actual, expected)
            self.assertTrue(
                torch.equal(
                    standalone_generator.get_state(),
                    bert_generator.get_state(),
                )
            )

    def test_policy_preserves_non_contiguous_input_and_original_values(self):
        collator = self.collator(
            mlm_probability=0.5,
            generator=torch.Generator().manual_seed(23),
        )
        contiguous = torch.tensor([[5, 6], [7, 8], [9, 10]])
        token_ids = contiguous.transpose(0, 1)
        original = token_ids.clone()

        input_ids, labels, attention_mask = collator(token_ids)

        torch.testing.assert_close(token_ids, original)
        self.assertEqual(input_ids.shape, token_ids.shape)
        self.assertEqual(labels.shape, token_ids.shape)
        self.assertEqual(attention_mask.shape, token_ids.shape)
        self.assertEqual(input_ids.dtype, torch.long)


class TestMaskedLanguageModelingDatasetPath(unittest.TestCase):
    def preset(self) -> BertSpecialTokenIds:
        return BertSpecialTokenIds(pad=0, unk=1, cls=2, sep=3, mask=4)

    def test_build_mlm_token_windows_preserves_unshifted_tokens(self):
        windows = build_mlm_token_windows(
            [5, 6, 7, 8, 9],
            sequence_length=6,
            special_token_ids=self.preset(),
        )

        torch.testing.assert_close(
            windows,
            torch.tensor(
                [
                    [2, 5, 6, 7, 8, 3],
                    [2, 9, 3, 0, 0, 0],
                ]
            ),
        )

    def test_build_mlm_token_windows_can_skip_special_insertion(self):
        windows = build_mlm_token_windows(
            [5, 6, 7, 8, 9],
            sequence_length=3,
            special_token_ids=self.preset(),
            add_special_tokens=False,
        )

        torch.testing.assert_close(
            windows,
            torch.tensor(
                [
                    [5, 6, 7],
                    [8, 9, 0],
                ]
            ),
        )

    def test_mlm_windows_reject_invalid_lengths_and_preserve_empty_geometry(self):
        with self.assertRaises(ValueError) as nonpositive_error:
            build_mlm_token_windows(
                [],
                sequence_length=0,
                special_token_ids=self.preset(),
            )
        self.assertEqual(
            str(nonpositive_error.exception),
            "sequence_length must be positive.",
        )
        for sequence_length in (1, 2):
            with self.subTest(sequence_length=sequence_length):
                with self.assertRaises(ValueError) as special_token_error:
                    build_mlm_token_windows(
                        [],
                        sequence_length=sequence_length,
                        special_token_ids=self.preset(),
                    )
                self.assertEqual(
                    str(special_token_error.exception),
                    "sequence_length must be at least 3 when adding [CLS] and [SEP].",
                )

        minimum_window = build_mlm_token_windows(
            [5],
            sequence_length=3,
            special_token_ids=self.preset(),
        )
        torch.testing.assert_close(
            minimum_window,
            torch.tensor([[2, 5, 3]]),
        )

        for token_ids in ([], torch.tensor([], dtype=torch.long)):
            with self.subTest(token_type=type(token_ids).__name__):
                windows = build_mlm_token_windows(
                    token_ids,
                    sequence_length=5,
                    special_token_ids=self.preset(),
                )
                self.assertEqual(windows.shape, torch.Size([0, 5]))
                self.assertEqual(windows.dtype, torch.long)

    def test_tensor_mlm_windows_without_specials_have_literal_padding(self):
        windows = build_mlm_token_windows(
            torch.tensor([5, 6, 7, 8]),
            sequence_length=3,
            special_token_ids=self.preset(),
            add_special_tokens=False,
        )

        torch.testing.assert_close(
            windows,
            torch.tensor([[5, 6, 7], [8, 0, 0]]),
        )

    def test_masked_language_adapters_preserve_requested_geometry_and_source(self):
        for dataset_cls in (
            PennTreebankMaskedLanguageModeling,
            WikiText2MaskedLanguageModeling,
            WikiText103MaskedLanguageModeling,
        ):
            with self.subTest(dataset_cls=dataset_cls.__name__):
                data = dataset_cls(batch_size=2, sequence_length=8, num_workers=0)

                self.assertEqual(data.batch_size, 2)
                self.assertEqual(data.sequence_length, 8)
                self.assertIsNotNone(data.torchtext_dataset)


if __name__ == "__main__":
    unittest.main()
