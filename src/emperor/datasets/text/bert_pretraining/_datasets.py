from __future__ import annotations

import random
from collections.abc import Iterable
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar

import torch
from torch.utils.data import DataLoader, TensorDataset

if TYPE_CHECKING:
    from emperor.datasets.text._corpus import CorpusSource
    from emperor.datasets.text._wordpiece import WordPieceTokenizer

from emperor.datasets._base import DataModule
from emperor.datasets.text._bert_vocabulary import (
    BERT_UNK_TOKEN,
    BertSpecialTokenIds,
    get_bert_special_token_ids,
)
from emperor.datasets.text._corpus import (
    PennTreebankSource,
    TextCorpus,
    WikiText2Source,
)
from emperor.datasets.text._masking_randomness import MaskingRandomness, SplitRandomness
from emperor.datasets.text.bert_pretraining._collation import (
    BertPretrainingCollator,
)
from emperor.datasets.text.bert_pretraining._examples import (
    build_bert_pretraining_examples,
)
from emperor.datasets.text.bert_pretraining._tokenizer import (
    BERT_PRETRAINING_TARGET_VOCAB_SIZE,
    train_local_wordpiece_tokenizer,
)


class _TorchTextBertPretraining(DataModule):
    target_vocab_size: int = BERT_PRETRAINING_TARGET_VOCAB_SIZE
    vocab_size: int = target_vocab_size
    num_classes: int = target_vocab_size
    flattened_input_dim: int = target_vocab_size
    sequence_length: int = 35
    torchtext_dataset: ClassVar[CorpusSource]
    train_split = "train"
    validation_split = "valid"
    test_split = "test"

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 35,
        target_vocab_size: int = BERT_PRETRAINING_TARGET_VOCAB_SIZE,
        mlm_probability: float = 0.15,
        random_next_probability: float = 0.5,
        root: str = "data",
        num_workers: int = 4,
        drop_last: bool | None = None,
        seed: int | None = None,
    ) -> None:
        if sequence_length < 5:
            raise ValueError("sequence_length must be at least 5.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0.")
        for name, value in (
            ("mlm_probability", mlm_probability),
            ("random_next_probability", random_next_probability),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0.0 and 1.0.")
        super().__init__(root=root, num_workers=num_workers)
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.target_vocab_size = target_vocab_size
        self.mlm_probability = mlm_probability
        self.random_next_probability = random_next_probability
        self.drop_last = drop_last
        self.seed = None if seed is None else int(seed)
        self.tokenizer: WordPieceTokenizer | None = None
        self.special_token_ids: BertSpecialTokenIds | None = None
        self.actual_vocab_size = 0
        self._collators: dict[SplitRandomness, BertPretrainingCollator] = {}

    @cached_property
    def _corpus(self) -> TextCorpus:
        return TextCorpus(self.root, self.torchtext_dataset, str.split)

    def prepare_data(self) -> None:
        self._corpus.prepare()

    def _dataset(self, split: str) -> Iterable[str]:
        return self._corpus.lines(split)

    @cached_property
    def _randomness(self) -> MaskingRandomness:
        return MaskingRandomness(self.seed)

    def state_dict(self) -> dict[str, object]:
        return self._randomness.state_dict() if "_randomness" in vars(self) else {}

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        if not state_dict:
            return
        if "_randomness" not in vars(self):
            self._randomness = MaskingRandomness.from_state_dict(state_dict)
            return
        previous_seed = self._randomness.seed
        self._randomness.load_state_dict(state_dict)
        if previous_seed == self._randomness.seed:
            return
        # Lightning can restore after setup. Rebuild sentence pair choices for
        # a restored unseeded run and retain datasets held by active loaders.
        for data, split, stream in (
            (getattr(self, "train", None), self.train_split, self._randomness.train),
            (getattr(self, "val", None), self.validation_split, self._randomness.valid),
            (getattr(self, "test", None), self.test_split, self._randomness.test),
        ):
            if data is not None:
                data.tensors = self._split_data(split, stream).tensors

    def _setup_fit(self) -> None:
        self._build_tokenizer()
        self.train = self._split_data(self.train_split, self._randomness.train)
        self.val = self._split_data(self.validation_split, self._randomness.valid)

    def _setup_validate(self) -> None:
        self._build_tokenizer()
        self.val = self._split_data(self.validation_split, self._randomness.valid)

    def _setup_test(self) -> None:
        self._build_tokenizer()
        self.test = self._split_data(self.test_split, self._randomness.test)

    def _split_data(self, split: str, stream: SplitRandomness) -> TensorDataset:
        return self._build_dataset(self._dataset(split), rng=random.Random(stream.seed))

    def _build_tokenizer(self) -> WordPieceTokenizer:
        if self.tokenizer is not None:
            return self.tokenizer
        self.tokenizer = train_local_wordpiece_tokenizer(
            self._dataset(self.train_split),
            vocab_size=self.target_vocab_size,
        )
        self.special_token_ids = get_bert_special_token_ids(self.tokenizer)
        self.actual_vocab_size = self.tokenizer.get_vocab_size(with_added_tokens=True)
        self._resolve_metadata(
            vocab_size=self.actual_vocab_size,
            flattened_input_dim=self.actual_vocab_size,
            num_classes=self.actual_vocab_size,
        )
        return self.tokenizer

    def _build_dataset(
        self,
        data_iter: Iterable[str],
        rng: random.Random | None,
    ) -> TensorDataset:
        if self.tokenizer is None or self.special_token_ids is None:
            raise RuntimeError("Tokenizer must be built before the dataset.")
        examples = build_bert_pretraining_examples(
            data_iter,
            tokenizer=self.tokenizer,
            sequence_length=self.sequence_length,
            special_token_ids=self.special_token_ids,
            random_next_probability=self.random_next_probability,
            rng=rng,
        )
        if not examples:
            return TensorDataset(
                torch.empty((0, self.sequence_length), dtype=torch.long),
                torch.empty((0, self.sequence_length), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )
        return TensorDataset(
            torch.stack([example.input_ids for example in examples]),
            torch.stack([example.token_type_ids for example in examples]),
            torch.stack([example.next_sentence_label for example in examples]),
        )

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        if train:
            return self._dataloader(self.train, self._randomness.train, train=True)
        return self._dataloader(self.val, self._randomness.valid)

    def _get_test_dataloader(self) -> DataLoader[object]:
        return self._dataloader(self.test, self._randomness.test)

    def _dataloader(
        self, data: TensorDataset, stream: SplitRandomness, *, train: bool = False
    ) -> DataLoader[object]:
        if self.special_token_ids is None:
            raise RuntimeError("Tokenizer must be built before creating loaders.")
        # Each split advances its own masking stream across loader requests.
        if stream not in self._collators:
            self._collators[stream] = BertPretrainingCollator(
                special_token_ids=self.special_token_ids,
                vocab_size=self.actual_vocab_size,
                mlm_probability=self.mlm_probability,
                generator=stream.masking,
            )
        return DataLoader(
            data,
            batch_size=self.batch_size,
            shuffle=train and len(data) > 0,
            num_workers=self.num_workers,
            drop_last=train if self.drop_last is None else self.drop_last,
            collate_fn=self._collators[stream],
            generator=stream.loader,
        )

    def _text_labels(self, indices: Iterable[int | torch.Tensor]) -> list[str]:
        tokenizer = self._build_tokenizer()
        return [
            tokenizer.id_to_token(int(index)) or BERT_UNK_TOKEN for index in indices
        ]

    def bert_special_token_ids(self) -> BertSpecialTokenIds:
        return get_bert_special_token_ids(self._build_tokenizer())


class PennTreebankBertPretraining(_TorchTextBertPretraining):
    torchtext_dataset = PennTreebankSource


class WikiText2BertPretraining(_TorchTextBertPretraining):
    torchtext_dataset = WikiText2Source
