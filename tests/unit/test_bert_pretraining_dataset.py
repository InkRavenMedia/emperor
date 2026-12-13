import random
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import SequentialSampler

from emperor.datasets.text._bert_vocabulary import (
    BertSpecialTokenIds,
    get_bert_special_token_ids,
)
from emperor.datasets.text.bert_pretraining import (
    PennTreebankBertPretraining,
    WikiText2BertPretraining,
)
from emperor.datasets.text.bert_pretraining._collation import (
    BertPretrainingCollator,
)
from emperor.datasets.text.bert_pretraining._examples import (
    build_bert_pretraining_examples,
    build_bert_sentence_pair_inputs,
)
from emperor.datasets.text.bert_pretraining._next_sentence import (
    build_bert_next_sentence_pairs,
)
from emperor.datasets.text.bert_pretraining._tokenizer import (
    train_local_wordpiece_tokenizer,
)

WORDPIECE_ROWS = (
    "apples pears oranges twelve donkeys",
    "horse queen dog cat mouse",
    "white bear badger cub panda",
    "green snake red fish violet",
    "fox monkey gorilla giraffe",
    "cat kitten kittens cats",
)

OFFLINE_TEXT_SPLITS = {
    "train": (
        "a b c",
        "d e f",
        "g h i",
        "j k l",
        "m n o",
    ),
    "valid": (
        "a d g",
        "b e h",
        "c f i",
    ),
    "test": (
        "g j m",
        "h k n",
        "i l o",
    ),
}


class RecordingPennTreebank(PennTreebankBertPretraining):
    def __init__(self, *args, **kwargs):
        self.requests = []
        super().__init__(*args, **kwargs)

    def _dataset(self, split: str):
        self.requests.append(split)
        return super()._dataset(split)


@dataclass(frozen=True)
class _LiteralEncoding:
    ids: list[int]


class _LiteralTokenizer:
    def __init__(self, token_ids_by_text: dict[str, list[int]]) -> None:
        self.token_ids_by_text = token_ids_by_text

    def encode(self, text: str) -> _LiteralEncoding:
        return _LiteralEncoding(self.token_ids_by_text[text])


class TestBertPretrainingDatasetHelpers(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        for dataset, filename in (
            (PennTreebankBertPretraining, "ptb.{}.txt"),
            (WikiText2BertPretraining, "wiki.{}.tokens"),
        ):
            for split, lines in OFFLINE_TEXT_SPLITS.items():
                Path(root, filename.format(split)).write_text(
                    "\n".join(lines), encoding="utf-8"
                )
            self.enterContext(
                patch.object(dataset.torchtext_dataset, "download", return_value=root)
            )

    def preset(self) -> BertSpecialTokenIds:
        return BertSpecialTokenIds(pad=0, unk=1, cls=2, sep=3, mask=4)

    def test_masks_are_independent_across_stage_orders(self):
        def draw(order, seed):
            data = WikiText2BertPretraining(
                batch_size=2,
                sequence_length=10,
                target_vocab_size=32,
                num_workers=0,
                drop_last=False,
                seed=seed,
                mlm_probability=0.5,
            )
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7)
                data.setup(None)
            loaders = {
                "train": data.train_dataloader(),
                "valid": data.val_dataloader(),
                "test": data.test_dataloader(),
            }
            return {split: next(iter(loaders[split]))[1] for split in order}

        stages = ("train", "valid", "test")
        for seed in (None, 0, 7):
            with self.subTest(seed=seed):
                normal = draw(stages, seed)
                alternate = draw(("test", "train", "valid"), seed)
                validation_first = draw(("valid", "test", "train"), seed)
                for split in stages:
                    torch.testing.assert_close(normal[split], alternate[split])
                    torch.testing.assert_close(normal[split], validation_first[split])

    def test_multiworker_masks_are_independent_and_repeatable_across_epochs(self):
        def draw(consume_training):
            data = WikiText2BertPretraining(
                batch_size=1,
                sequence_length=10,
                target_vocab_size=32,
                mlm_probability=0.5,
            )
            data.seed = 7
            data.num_workers = 2
            data.setup("fit")
            if consume_training:
                list(data.train_dataloader())

            def positions(adapter):
                return torch.cat(
                    [labels != -100 for _, labels, *_ in adapter.val_dataloader()]
                )

            first = positions(data)
            state = data.state_dict()
            second = positions(data)
            if consume_training:
                restored = WikiText2BertPretraining(
                    seed=7,
                    num_workers=2,
                    batch_size=1,
                    sequence_length=10,
                    target_vocab_size=32,
                    mlm_probability=0.5,
                )
                restored.load_state_dict(state)
                restored.setup("validate")
                torch.testing.assert_close(second, positions(restored))
            return first, second

        epochs = draw(consume_training=True)
        for actual, replay in zip(epochs, draw(consume_training=False), strict=True):
            torch.testing.assert_close(actual, replay)
        self.assertFalse(torch.equal(epochs[0], epochs[1]))
        self.assertFalse(torch.equal(epochs[0][0], epochs[0][1]))

    def test_validation_retains_partial_batch_unless_explicitly_dropped(self):
        for options, counts in [
            ({}, (1, 1, 1)),
            ({"drop_last": True}, (1, 0, 0)),
            ({"drop_last": False}, (2, 1, 1)),
        ]:
            with self.subTest(options=options):
                data = WikiText2BertPretraining(
                    batch_size=3, sequence_length=10, num_workers=0, seed=0, **options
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

    def test_dataset_rejects_sequence_lengths_without_pair_capacity(self):
        with self.assertRaisesRegex(ValueError, "sequence_length must be at least 5"):
            PennTreebankBertPretraining(sequence_length=4)

    def test_prepare_downloads_without_materializing_splits(self):
        data = PennTreebankBertPretraining(root="offline-root", num_workers=0)
        source = data.torchtext_dataset
        with patch.object(source, "splits", wraps=source.splits) as reader:
            data.prepare_data()
            source.download.assert_called_once_with("offline-root")
            reader.assert_not_called()
            data.setup(None)
            reader.assert_called_once()

    def test_invalid_loader_and_probability_options_fail_before_io(self):
        for name, value in (
            ("batch_size", 0),
            ("mlm_probability", -1.0),
            ("random_next_probability", 1.1),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                PennTreebankBertPretraining(**{name: value})
        PennTreebankBertPretraining.torchtext_dataset.download.assert_not_called()

    def test_masking_stream_advances_across_repeated_loaders(self):
        data = WikiText2BertPretraining(
            batch_size=2, sequence_length=10, num_workers=0, seed=13
        )
        data.setup("validate")
        first = next(iter(data.val_dataloader()))[1]
        second = next(iter(data.val_dataloader()))[1]
        self.assertFalse(torch.equal(first, second))

    def test_unseeded_instances_draw_independent_base_seeds_at_setup(self):
        def prepared():
            data = RecordingPennTreebank(seed=None, num_workers=0)
            data.setup("fit")
            self.assertIsNone(data.seed)
            return data.train_dataloader().generator.initial_seed()

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            first = prepared()
            self.assertNotEqual(first, prepared())
            torch.random.default_generator.manual_seed(7)
            self.assertEqual(first, prepared())

    def test_resume_reproduces_next_shuffle_masks_and_sentence_pairs(self):
        for seed in (None, 0, 7):
            with self.subTest(seed=seed):

                def build(seed=seed):
                    module = PennTreebankBertPretraining(
                        seed=seed, batch_size=2, num_workers=0, sequence_length=10
                    )
                    module.setup()
                    return module

                def batches(data):
                    return [
                        next(iter(loader()))
                        for loader in (
                            data.train_dataloader,
                            data.val_dataloader,
                            data.test_dataloader,
                        )
                    ]

                original = build()
                batches(original)
                saved = original.state_dict()
                expected = batches(original)
                restored = build()
                restored.load_state_dict(saved)
                for batch, replay in zip(expected, batches(restored), strict=True):
                    for tensor, actual in zip(batch, replay, strict=True):
                        torch.testing.assert_close(tensor, actual)

    def test_pre_setup_checkpoint_keeps_global_rng_and_late_seed_injection(self):
        data = WikiText2BertPretraining(num_workers=0)
        state = torch.random.get_rng_state()
        self.assertEqual(data.state_dict(), {})
        data.load_state_dict({})
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        data.seed = 0
        data.setup("fit")
        self.assertEqual(data.train_dataloader().generator.initial_seed(), 0)

    def test_invalid_masking_checkpoint_does_not_change_loaded_streams(self):
        data = WikiText2BertPretraining(seed=0, num_workers=0)
        data.setup("validate")
        original = data.state_dict()
        for key in ("seed", "test_masking"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                data.load_state_dict({**original, key: None})
        with self.assertRaisesRegex(ValueError, "seed"):
            data.load_state_dict({**original, "seed": 3})
        torch.testing.assert_close(original, data.state_dict())

    def test_restore_before_setup_replays_unseeded_validation(self):
        first = WikiText2BertPretraining(batch_size=2, num_workers=0)
        first.setup("validate")
        next(iter(first.val_dataloader()))
        restored = WikiText2BertPretraining(batch_size=2, num_workers=0)
        rng_state = torch.random.get_rng_state()
        restored.load_state_dict(first.state_dict())
        torch.testing.assert_close(torch.random.get_rng_state(), rng_state)
        restored.setup("validate")
        torch.testing.assert_close(
            next(iter(first.val_dataloader())), next(iter(restored.val_dataloader()))
        )

    def test_restore_validation_keeps_loaded_references_and_missing_stages(self):
        original = WikiText2BertPretraining(seed=9, batch_size=2, num_workers=0)
        original.setup("validate")
        restored = WikiText2BertPretraining(seed=None, batch_size=2, num_workers=0)
        restored.setup("validate")
        loader = restored.val_dataloader()
        restored.load_state_dict(original.state_dict())
        self.assertFalse(hasattr(restored, "train"))
        self.assertFalse(hasattr(restored, "test"))
        torch.testing.assert_close(
            next(iter(loader)), next(iter(original.val_dataloader()))
        )

    def test_validate_and_test_stages_reuse_train_owned_tokenizer(self):
        data = RecordingPennTreebank(
            batch_size=2,
            sequence_length=8,
            target_vocab_size=32,
            num_workers=0,
            drop_last=False,
            seed=7,
        )

        data.setup("validate")
        tokenizer = data.tokenizer
        validation_loader = data.val_dataloader()
        data.setup("test")
        test_loader = data.test_dataloader()

        self.assertEqual(
            data.requests,
            ["train", "valid", "test"],
        )
        self.assertIs(data.tokenizer, tokenizer)
        self.assertIsInstance(validation_loader.sampler, SequentialSampler)
        self.assertIsInstance(test_loader.sampler, SequentialSampler)
        self.assertEqual(next(iter(validation_loader))[0].shape, torch.Size([2, 8]))
        self.assertEqual(next(iter(test_loader))[0].shape, torch.Size([2, 8]))

    def test_dataset_build_requires_a_train_owned_tokenizer(self):
        data = RecordingPennTreebank(num_workers=0)

        with self.assertRaisesRegex(
            RuntimeError,
            "Tokenizer must be built before the dataset",
        ):
            data._build_dataset(iter(("alpha", "beta")), rng=None)

    def test_loader_build_requires_the_masking_collator(self):
        data = RecordingPennTreebank(num_workers=0)
        empty_dataset = torch.utils.data.TensorDataset(torch.empty((0, 8)))

        with self.assertRaisesRegex(
            RuntimeError,
            "Tokenizer must be built before creating loaders",
        ):
            data._dataloader(empty_dataset, data._randomness.valid)

    def test_empty_text_units_build_ranked_long_dataset_tensors(self):
        data = RecordingPennTreebank(
            sequence_length=8,
            target_vocab_size=32,
            num_workers=0,
        )
        data.bert_special_token_ids()

        dataset = data._build_dataset(iter(("", "   ")), rng=None)

        self.assertEqual(
            tuple(tensor.shape for tensor in dataset.tensors),
            (torch.Size([0, 8]), torch.Size([0, 8]), torch.Size([0])),
        )
        self.assertTrue(all(tensor.dtype == torch.long for tensor in dataset.tensors))

    def test_special_ids_and_text_labels_auto_build_tokenizer_once(self):
        data = RecordingPennTreebank(
            target_vocab_size=32,
            num_workers=0,
        )

        labels = data._text_labels([0, 1, 999])
        tokenizer = data.tokenizer
        token_ids = data.bert_special_token_ids()
        repeated_labels = data._text_labels([token_ids.pad, token_ids.unk])
        second_token_ids = data.bert_special_token_ids()

        self.assertEqual(token_ids, self.preset())
        self.assertEqual(second_token_ids, self.preset())
        self.assertEqual(labels, ["[PAD]", "[UNK]", "[UNK]"])
        self.assertEqual(repeated_labels, ["[PAD]", "[UNK]"])
        self.assertIs(data.tokenizer, tokenizer)
        self.assertEqual(
            data.requests,
            ["train"],
        )

    def test_line_reader_skips_empty_eos_and_flushes_final_buffer(self):
        example = SimpleNamespace(
            text=["<eos>", "alpha", "<eos>", "<eos>", "beta", "gamma"]
        )
        splits = (SimpleNamespace(examples=[example]),) * 3
        data = PennTreebankBertPretraining()
        with patch.object(data.torchtext_dataset, "splits", return_value=splits):
            self.assertEqual(tuple(data._dataset("train")), ("alpha", "beta gamma"))

    def test_wordpiece_merge_ties_and_continuation_ids_are_repeatable(self):
        for size in (64, 128, 30522):
            with self.subTest(target=size):
                first = train_local_wordpiece_tokenizer(
                    iter(WORDPIECE_ROWS), vocab_size=size
                )
                another = train_local_wordpiece_tokenizer(
                    reversed(WORDPIECE_ROWS), vocab_size=size
                )
                self.assertEqual(first.get_vocab(), another.get_vocab())
                self.assertEqual(
                    first.encode(WORDPIECE_ROWS[0]).ids,
                    another.encode(WORDPIECE_ROWS[0].upper()).ids,
                )
                self.assertEqual(get_bert_special_token_ids(first), self.preset())
                self.assertEqual(first.encode("[MASK] cat").ids[0], self.preset().mask)
                self.assertNotEqual(first.encode("apples").ids, [self.preset().unk])
                self.assertEqual(first.encode("☃").ids, [self.preset().unk])
                self.assertEqual(
                    first.decode(first.encode("cat").ids).replace(" ##", ""), "cat"
                )

    def test_seeded_wordpiece_training_reproduces_held_out_masks(self):
        root = PennTreebankBertPretraining.torchtext_dataset.download.return_value
        for split in ("train", "valid", "test"):
            Path(root, f"ptb.{split}.txt").write_text(
                "\n".join(WORDPIECE_ROWS), encoding="utf-8"
            )

        def batch():
            data = PennTreebankBertPretraining(
                seed=7,
                num_workers=0,
                batch_size=2,
                sequence_length=30,
                target_vocab_size=64,
                mlm_probability=0.5,
            )
            data.setup("validate")
            return next(iter(data.val_dataloader()))

        torch.testing.assert_close(batch(), batch())

    def test_local_wordpiece_tokenizer_uses_fixed_bert_special_ids(self):
        tokenizer = train_local_wordpiece_tokenizer(
            ["Hello world", "hello there world"],
            vocab_size=24,
        )

        token_ids = get_bert_special_token_ids(tokenizer)

        self.assertEqual(token_ids, self.preset())
        self.assertEqual(tokenizer.token_to_id("[PAD]"), 0)
        self.assertEqual(tokenizer.token_to_id("[MASK]"), 4)

    def test_local_wordpiece_tokenizer_uses_unknown_fallback_for_blank_corpus(self):
        for text_units in ([], ["", "   "]):
            with self.subTest(text_units=text_units):
                tokenizer = train_local_wordpiece_tokenizer(
                    text_units,
                    vocab_size=12,
                )

                self.assertEqual(get_bert_special_token_ids(tokenizer), self.preset())
                self.assertEqual(tokenizer.encode("unseen-token").ids, [1, 1, 1])

    def test_sentence_pair_inputs_have_cls_sep_token_types_and_padding(self):
        input_ids, token_type_ids = build_bert_sentence_pair_inputs(
            tokens_a=[5],
            tokens_b=[6],
            sequence_length=7,
            special_token_ids=self.preset(),
        )

        torch.testing.assert_close(
            input_ids,
            torch.tensor([2, 5, 3, 6, 3, 0, 0]),
        )
        torch.testing.assert_close(
            token_type_ids,
            torch.tensor([0, 0, 0, 1, 1, 0, 0]),
        )

    def test_sentence_pair_inputs_truncate_longest_first(self):
        input_ids, token_type_ids = build_bert_sentence_pair_inputs(
            tokens_a=[5, 6, 7],
            tokens_b=[8, 9],
            sequence_length=7,
            special_token_ids=self.preset(),
        )

        torch.testing.assert_close(
            input_ids,
            torch.tensor([2, 5, 6, 3, 8, 9, 3]),
        )
        torch.testing.assert_close(
            token_type_ids,
            torch.tensor([0, 0, 0, 0, 1, 1, 1]),
        )

    def test_sentence_pair_inputs_reject_an_empty_segment(self):
        for tokens_a, tokens_b in (([], [5]), ([5], [])):
            with self.subTest(tokens_a=tokens_a, tokens_b=tokens_b):
                with self.assertRaises(ValueError) as raised:
                    build_bert_sentence_pair_inputs(
                        tokens_a=tokens_a,
                        tokens_b=tokens_b,
                        sequence_length=5,
                        special_token_ids=self.preset(),
                    )
                self.assertEqual(
                    str(raised.exception),
                    "Both sentence-pair segments must contain tokens.",
                )

    def test_sentence_pair_inputs_require_room_for_both_segments(self):
        with self.assertRaises(ValueError) as raised:
            build_bert_sentence_pair_inputs(
                tokens_a=[5],
                tokens_b=[6],
                sequence_length=4,
                special_token_ids=self.preset(),
            )
        self.assertEqual(
            str(raised.exception),
            "sequence_length must be at least 5 for BERT pairs.",
        )

    def test_sentence_pair_inputs_truncate_the_longer_second_segment(self):
        input_ids, token_type_ids = build_bert_sentence_pair_inputs(
            tokens_a=[5, 6],
            tokens_b=[7, 8, 9],
            sequence_length=7,
            special_token_ids=self.preset(),
        )

        torch.testing.assert_close(input_ids, torch.tensor([2, 5, 6, 3, 7, 8, 3]))
        torch.testing.assert_close(
            token_type_ids,
            torch.tensor([0, 0, 0, 0, 1, 1, 1]),
        )

    def test_sentence_pair_input_tie_truncates_the_first_segment(self):
        input_ids, token_type_ids = build_bert_sentence_pair_inputs(
            tokens_a=[5, 6, 7],
            tokens_b=[8, 9, 10],
            sequence_length=8,
            special_token_ids=self.preset(),
        )

        torch.testing.assert_close(
            input_ids,
            torch.tensor([2, 5, 6, 3, 8, 9, 10, 3]),
        )
        torch.testing.assert_close(
            token_type_ids,
            torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
        )

    def test_next_sentence_pairs_label_adjacent_and_random_next(self):
        pairs = build_bert_next_sentence_pairs(
            ["alpha", "beta", "gamma", "delta"],
            random_next_probability=1.0,
            rng=random.Random(0),
        )

        self.assertGreater(len(pairs), 0)
        for pair in pairs:
            with self.subTest(sentence_a_index=pair.sentence_a_index):
                self.assertEqual(pair.next_sentence_label, 1)
                self.assertNotEqual(pair.sentence_b_index, pair.sentence_a_index)
                self.assertNotEqual(pair.sentence_b_index, pair.sentence_a_index + 1)

        positive_pairs = build_bert_next_sentence_pairs(
            ["alpha", "beta", "gamma", "delta"],
            random_next_probability=0.0,
            rng=random.Random(0),
        )
        for pair in positive_pairs:
            with self.subTest(positive_sentence_a_index=pair.sentence_a_index):
                self.assertEqual(pair.next_sentence_label, 0)
                self.assertEqual(pair.sentence_b_index, pair.sentence_a_index + 1)

    def test_next_sentence_pairs_reject_invalid_random_probability(self):
        for probability in (-0.1, 1.1):
            with self.subTest(probability=probability):
                with self.assertRaisesRegex(
                    ValueError,
                    "random_next_probability must be between 0.0 and 1.0",
                ):
                    build_bert_next_sentence_pairs(
                        ["alpha", "beta"],
                        random_next_probability=probability,
                    )

    def test_next_sentence_pairs_require_two_normalized_units(self):
        self.assertEqual(
            build_bert_next_sentence_pairs(
                ["  ", "only unit", ""],
                random_next_probability=1.0,
                rng=random.Random(0),
            ),
            [],
        )

    def test_build_bert_pretraining_examples_uses_tokenizer_and_pair_labels(self):
        tokenizer = train_local_wordpiece_tokenizer(
            ["alpha beta", "gamma delta", "epsilon zeta"],
            vocab_size=32,
        )
        examples = build_bert_pretraining_examples(
            ["alpha beta", "gamma delta", "epsilon zeta"],
            tokenizer=tokenizer,
            sequence_length=8,
            special_token_ids=get_bert_special_token_ids(tokenizer),
            random_next_probability=0.0,
            rng=random.Random(0),
        )

        self.assertGreater(len(examples), 0)
        self.assertEqual(examples[0].input_ids.shape, torch.Size([8]))
        self.assertEqual(examples[0].token_type_ids.shape, torch.Size([8]))
        self.assertEqual(examples[0].next_sentence_label.item(), 0)

    def test_example_builder_skips_pairs_with_an_empty_tokenizer_encoding(self):
        examples = build_bert_pretraining_examples(
            ["empty", "tokens"],
            tokenizer=_LiteralTokenizer({"empty": [], "tokens": [5]}),
            sequence_length=8,
            special_token_ids=self.preset(),
            random_next_probability=0.0,
            rng=random.Random(0),
        )

        self.assertEqual(examples, [])

    def test_example_builder_skips_pairs_that_cannot_fit_the_sequence(self):
        examples = build_bert_pretraining_examples(
            ["alpha", "beta"],
            tokenizer=_LiteralTokenizer({"alpha": [5], "beta": [6]}),
            sequence_length=4,
            special_token_ids=self.preset(),
            random_next_probability=0.0,
            rng=random.Random(0),
        )

        self.assertEqual(examples, [])

    def test_bert_pretraining_collator_outputs_canonical_batch(self):
        token_ids = self.preset()
        collator = BertPretrainingCollator(
            special_token_ids=token_ids,
            vocab_size=12,
            mlm_probability=1.0,
            mask_replace_probability=1.0,
            random_replace_probability=0.0,
        )

        batch = [
            (
                torch.tensor([2, 5, 3, 6, 3, 0]),
                torch.tensor([0, 0, 0, 1, 1, 0]),
                torch.tensor(1),
            )
        ]

        (
            input_ids,
            mlm_labels,
            attention_mask,
            token_type_ids,
            next_sentence_labels,
        ) = collator(batch)

        torch.testing.assert_close(input_ids, torch.tensor([[2, 4, 3, 4, 3, 0]]))
        torch.testing.assert_close(
            mlm_labels,
            torch.tensor([[-100, 5, -100, 6, -100, -100]]),
        )
        torch.testing.assert_close(attention_mask, torch.tensor([[1, 1, 1, 1, 1, 0]]))
        torch.testing.assert_close(token_type_ids, torch.tensor([[0, 0, 0, 1, 1, 0]]))
        torch.testing.assert_close(next_sentence_labels, torch.tensor([1]))

    def test_bert_pretraining_collator_rejects_an_empty_batch(self):
        collator = BertPretrainingCollator(
            special_token_ids=self.preset(),
            vocab_size=12,
        )

        with self.assertRaisesRegex(
            ValueError,
            "BertPretrainingCollator received no samples",
        ):
            collator([])

    def test_bert_pretraining_collator_rejects_malformed_samples(self):
        collator = BertPretrainingCollator(
            special_token_ids=self.preset(),
            vocab_size=12,
        )

        for sample in (object(), (torch.tensor([5]), torch.tensor([0]))):
            with self.subTest(sample=sample):
                with self.assertRaisesRegex(
                    TypeError,
                    "BertPretrainingCollator expects samples containing",
                ):
                    collator([sample])

    def test_dataset_classes_expose_pretraining_metadata(self):
        for dataset_cls in (PennTreebankBertPretraining, WikiText2BertPretraining):
            with self.subTest(dataset_cls=dataset_cls.__name__):
                data = dataset_cls(batch_size=2, sequence_length=8, num_workers=0)

                self.assertEqual(data.batch_size, 2)
                self.assertEqual(data.sequence_length, 8)
                self.assertIsNotNone(data.torchtext_dataset)

    def test_pinned_source_preserves_text_units(self):
        for dataset_cls in (
            PennTreebankBertPretraining,
            WikiText2BertPretraining,
        ):
            with self.subTest(dataset_cls=dataset_cls.__name__):
                data = dataset_cls(num_workers=0)

                text_units = tuple(data._dataset("train"))

                self.assertEqual(text_units, OFFLINE_TEXT_SPLITS["train"])

    def test_catalogued_adapters_produce_deterministic_offline_batch(self):
        for dataset_cls in (
            PennTreebankBertPretraining,
            WikiText2BertPretraining,
        ):
            with self.subTest(dataset_cls=dataset_cls.__name__):
                batches = []
                for _ in range(2):
                    data = dataset_cls(
                        batch_size=2,
                        sequence_length=10,
                        target_vocab_size=32,
                        num_workers=0,
                        drop_last=False,
                        seed=11,
                    )
                    data.setup("fit")
                    batches.append(next(iter(data.train_dataloader())))

                for first, second in zip(*batches, strict=True):
                    torch.testing.assert_close(first, second)
                    self.assertEqual(first.dtype, torch.long)

                (
                    input_ids,
                    mlm_labels,
                    attention_mask,
                    token_type_ids,
                    next_sentence_labels,
                ) = batches[0]
                self.assertEqual(input_ids.shape, torch.Size([2, 10]))
                self.assertEqual(mlm_labels.shape, torch.Size([2, 10]))
                self.assertEqual(attention_mask.shape, torch.Size([2, 10]))
                self.assertEqual(token_type_ids.shape, torch.Size([2, 10]))
                self.assertEqual(next_sentence_labels.shape, torch.Size([2]))


if __name__ == "__main__":
    unittest.main()
