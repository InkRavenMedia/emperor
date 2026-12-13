"""Masked token windows over the training vocabulary of a pinned corpus."""

from collections.abc import Iterable
from functools import cached_property

from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from emperor.datasets._base import DataModule
from emperor.datasets._vocabulary import (
    Vocabulary,
    basic_english_tokenizer,
    build_vocabulary,
)
from emperor.datasets.text._bert_vocabulary import (
    BERT_SPECIAL_TOKENS,
    BERT_UNK_TOKEN,
    BertSpecialTokenIds,
    get_bert_special_token_ids,
)
from emperor.datasets.text._corpus import (
    CorpusSource,
    PennTreebankSource,
    TextCorpus,
    WikiText2Source,
    WikiText103Source,
)
from emperor.datasets.text._masking_randomness import MaskingRandomness, SplitRandomness
from emperor.datasets.text.masked_language_modeling._collation import (
    MaskedLanguageModelingCollator,
)
from emperor.datasets.text.masked_language_modeling._windows import (
    build_mlm_token_windows,
)


class _TorchTextMaskedLanguageModeling(DataModule):
    vocab_size: int = 0
    num_classes: int = 0
    flattened_input_dim: int = 0
    sequence_length: int = 35
    torchtext_dataset: CorpusSource
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    train_split = "train"
    validation_split = "valid"
    test_split = "test"

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 35,
        mlm_probability: float = 0.15,
        root: str = "data",
        num_workers: int = 4,
        drop_last: bool | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(root=root, num_workers=num_workers)
        if not 0.0 <= mlm_probability <= 1.0:
            raise ValueError("mlm_probability must be between 0.0 and 1.0.")
        if batch_size <= 0 or sequence_length < 3:
            raise ValueError(
                "A positive batch size and at least three tokens are required."
            )
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.mlm_probability = mlm_probability
        self.drop_last = drop_last
        self.tokenizer = basic_english_tokenizer()
        self.vocab: Vocabulary | None = None
        self.special_token_ids: BertSpecialTokenIds | None = None
        self.seed = seed
        self._collators: dict[SplitRandomness, MaskedLanguageModelingCollator] = {}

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
        self._randomness.load_state_dict(state_dict)

    @cached_property
    def _corpus(self) -> TextCorpus:
        return TextCorpus(self.root, type(self).torchtext_dataset, self.tokenizer)

    def prepare_data(self) -> None:
        self._corpus.prepare()

    def _setup_fit(self) -> None:
        self._build_vocab()
        self.train = self._build_dataset(self._tokens(self.train_split))
        self.val = self._build_dataset(self._tokens(self.validation_split))

    def _setup_validate(self) -> None:
        self._build_vocab()
        self.val = self._build_dataset(self._tokens(self.validation_split))

    def _setup_test(self) -> None:
        self._build_vocab()
        self.test = self._build_dataset(self._tokens(self.test_split))

    def _get_test_dataloader(self) -> DataLoader[tuple[Tensor, ...]]:
        return self._dataloader(self.test, self._randomness.test, train=False)

    def _tokens(self, split: str) -> Iterable[str]:
        # Field inserts <eos> at line breaks. Masked windows supply their own
        # sentence markers and consume only the original words.
        return (word for word in self._corpus.tokens(split) if word != "<eos>")

    def _build_vocab(self) -> None:
        if self.vocab is not None:
            return
        vocab = build_vocabulary(
            [self._tokens(self.train_split)],
            specials=BERT_SPECIAL_TOKENS,
            unknown_token=BERT_UNK_TOKEN,
        )
        special_ids = get_bert_special_token_ids(vocab)
        self.vocab = vocab
        self.special_token_ids = special_ids
        self._resolve_metadata(
            vocab_size=len(vocab),
            flattened_input_dim=len(vocab),
            num_classes=len(vocab),
        )

    def _build_dataset(self, words: Iterable[str]) -> TensorDataset:
        if self.vocab is None or self.special_token_ids is None:
            raise RuntimeError("Vocabulary must be built before the dataset.")
        tokens = self.vocab(words)
        windows = build_mlm_token_windows(
            tokens,
            sequence_length=self.sequence_length,
            special_token_ids=self.special_token_ids,
            add_special_tokens=True,
        )
        return TensorDataset(windows)

    def get_dataloader(self, train: bool) -> DataLoader[tuple[Tensor, ...]]:
        data = self.train if train else self.val
        stream = self._randomness.train if train else self._randomness.valid
        return self._dataloader(data, stream, train=train)

    def _dataloader(
        self, data: TensorDataset, stream: SplitRandomness, *, train: bool
    ) -> DataLoader[tuple[Tensor, ...]]:
        if self.special_token_ids is None or self.vocab is None:
            raise RuntimeError("Vocabulary must be built before creating loaders.")
        if stream not in self._collators:
            self._collators[stream] = MaskedLanguageModelingCollator(
                special_token_ids=self.special_token_ids,
                vocab_size=len(self.vocab),
                mlm_probability=self.mlm_probability,
                generator=stream.masking,
            )
        return DataLoader(
            data,
            batch_size=self.batch_size,
            shuffle=train and len(data) > 0,
            num_workers=self.num_workers,
            drop_last=train if self.drop_last is None else self.drop_last,
            generator=stream.loader,
            collate_fn=self._collators[stream],
        )

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        assert self.vocab is not None
        return [self.vocab.lookup_token(int(i)) for i in indices]

    def bert_special_token_ids(self) -> BertSpecialTokenIds:
        if self.vocab is None:
            self._build_vocab()
        assert self.special_token_ids is not None
        return self.special_token_ids


class PennTreebankMaskedLanguageModeling(_TorchTextMaskedLanguageModeling):
    vocab_size: int = 10000
    num_classes: int = vocab_size
    flattened_input_dim: int = vocab_size
    sequence_length: int = 35
    torchtext_dataset = PennTreebankSource


class WikiText2MaskedLanguageModeling(_TorchTextMaskedLanguageModeling):
    vocab_size: int = 28782
    num_classes: int = vocab_size
    flattened_input_dim: int = vocab_size
    sequence_length: int = 35
    torchtext_dataset = WikiText2Source


class WikiText103MaskedLanguageModeling(_TorchTextMaskedLanguageModeling):
    vocab_size: int = 267735
    num_classes: int = vocab_size
    flattened_input_dim: int = vocab_size
    sequence_length: int = 35
    torchtext_dataset = WikiText103Source
