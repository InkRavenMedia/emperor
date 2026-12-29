from __future__ import annotations

import random
import re
from collections.abc import Iterable, Iterator, Mapping
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import torch
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

from emperor.datasets._base import DataModule
from emperor.datasets.text._raw_wikitext import WikiTextSplit
from emperor.datasets.text.bert_pretraining._validation import BertPretrainingValidator

if TYPE_CHECKING:
    from emperor.datasets.text._raw_wikitext import CachedRows, RawText
    from emperor.datasets.text._wordpiece import PreTokenizer
from emperor.embedding.hierarchical.decoder import OUTPUT_SYMBOLS

from ._masked_words import BertMaskedWordBatch, BertWordPair
from ._next_sentence import BertNextSentencePair
from ._predictive import BertPredictiveBatch

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+")
_WORD_PATTERN = r"[\p{L}\p{N}\p{M}]+(?:['’\-‐‑][\p{L}\p{N}\p{M}]+)*|\S"


class _Sentence(TypedDict):
    document: int
    words: list[str]


class _SentencePairs(torch.utils.data.Dataset[BertWordPair]):
    def __init__(
        self,
        sentences: CachedRows[_Sentence],
        seed: int,
        random_next_probability: float,
    ) -> None:
        self.sentences = sentences
        self.seed = seed
        self.random_next_probability = random_next_probability

    @staticmethod
    def word_splitter() -> PreTokenizer:
        return Split(Regex(_WORD_PATTERN), behavior="removed", invert=True)

    @classmethod
    def rows(
        cls, source: Iterable[Mapping[str, str]], max_words: int
    ) -> Iterator[_Sentence]:
        pre_tokenizer = cls.word_splitter()
        document = 0
        for row in source:
            for line in row["text"].splitlines():
                if WikiTextSplit.is_article_heading(line):
                    document += 1
                    continue
                for sentence in _SENTENCE_BOUNDARY.split(line):
                    pieces = pre_tokenizer.pre_tokenize_str(sentence)
                    if pieces:
                        yield {
                            "document": document,
                            "words": [word for word, _ in pieces[:max_words]],
                        }

    def __len__(self) -> int:
        return max(0, len(self.sentences) - 1)

    def __getitem__(self, index: int) -> BertWordPair:
        first = self.sentences[index]
        next_sentence = self.sentences[index + 1]
        has_successor = first["document"] == next_sentence["document"]
        second_index, label = BertNextSentencePair.sample_successor(
            len(self.sentences),
            index,
            has_successor,
            self.random_next_probability,
            random.Random(self.seed + index),
        )
        second = (
            next_sentence if second_index == index + 1 else self.sentences[second_index]
        )
        return first["words"], second["words"], label


class _DocumentWindows(torch.utils.data.Dataset[list[str]]):
    def __init__(self, windows: CachedRows[_Sentence]) -> None:
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> list[str]:
        return self.windows[index]["words"]

    @staticmethod
    def rows(
        source: Iterable[Mapping[str, str]], max_words: int
    ) -> Iterator[_Sentence]:
        splitter = _SentencePairs.word_splitter()
        words: list[str] = []
        document = 0
        for row in source:
            for line in row["text"].splitlines():
                if WikiTextSplit.is_article_heading(line):
                    if words:
                        yield {"document": document, "words": words}
                    words = []
                    document += 1
                    continue
                for word, _ in splitter.pre_tokenize_str(line):
                    if not any(c.isalnum() for c in word):
                        continue
                    words.append(word)
                    if len(words) == max_words:
                        yield {"document": document, "words": words}
                        words = []
        if words:
            yield {"document": document, "words": words}


class _WikiTextBertHierarchical(DataModule):
    VALIDATOR = BertPretrainingValidator

    flattened_input_dim = OUTPUT_SYMBOLS
    num_classes = OUTPUT_SYMBOLS
    sequence_length = 35
    hierarchical_masked_word_flag = True
    _subset: str

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 35,
        max_token_bytes: int = 64,
        mlm_probability: float = 0.15,
        random_next_probability: float = 0.5,
        root: str = "data",
        num_workers: int = 4,
        seed: int | None = None,
        continuation_length: int = 0,
    ) -> None:
        super().__init__(root=root, num_workers=num_workers)
        self.VALIDATOR.validate_hierarchical_settings(
            batch_size,
            sequence_length,
            max_token_bytes,
            mlm_probability,
            random_next_probability,
            continuation_length,
        )
        self.continuation_length = continuation_length
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.max_token_bytes = max_token_bytes
        self.mlm_probability = mlm_probability
        self.random_next_probability = random_next_probability
        self.seed = seed

    def _dataset(self, split: str) -> RawText:
        return WikiTextSplit.load(self._subset, split, self.root)

    def prepare_data(self) -> None:
        for split in ("train", "validation", "test"):
            self._dataset(split)

    def _build_split(
        self, split: str, offset: int
    ) -> _SentencePairs | _DocumentWindows:
        source = WikiTextSplit(self._dataset(split))
        identity = f"masked-bert-v1:{split}:{source.fingerprint}:{self.sequence_length}"
        arrow = import_module("datasets")
        if self.continuation_length:
            windows = source.cached_rows(
                _DocumentWindows.rows,
                options={"max_words": self.sequence_length + self.continuation_length},
                schema={
                    "document": arrow.Value("int64"),
                    "words": arrow.Sequence(arrow.Value("string")),
                },
                identity=f"predictive-v1:{identity}:{self.continuation_length}",
                cache_dir=Path(self.root) / "bert_predictive_words",
            )
            return _DocumentWindows(windows)
        sentences = source.cached_rows(
            _SentencePairs.rows,
            options={"max_words": self.sequence_length - 4},
            schema={
                "document": arrow.Value("int64"),
                "words": arrow.Sequence(arrow.Value("string")),
            },
            identity=identity,
            cache_dir=Path(self.root) / "bert_masked_word_sentences",
        )
        seed = (
            int(torch.empty((), dtype=torch.long).random_().item())
            if self.seed is None
            else self.seed + offset
        )
        return _SentencePairs(sentences, seed, self.random_next_probability)

    def _setup_fit(self) -> None:
        self.train = self._build_split("train", 0)
        self._setup_validate()

    def _setup_validate(self) -> None:
        self.val = self._build_split("validation", 1)

    def _setup_test(self) -> None:
        self.test = self._build_split("test", 2)

    def _loader(
        self, data: _SentencePairs | _DocumentWindows, train: bool = False
    ) -> torch.utils.data.DataLoader[object]:
        generator = (
            torch.Generator().manual_seed(self.seed) if self.seed is not None else None
        )
        return torch.utils.data.DataLoader(
            data,
            batch_size=self.batch_size,
            shuffle=train and len(data) > 0,
            num_workers=self.num_workers,
            generator=generator,
            collate_fn=partial(
                partial(
                    BertPredictiveBatch.collate,
                    continuation_length=self.continuation_length,
                )
                if self.continuation_length
                else BertMaskedWordBatch.collate,
                sequence_length=self.sequence_length,
                max_token_bytes=self.max_token_bytes,
                mlm_probability=self.mlm_probability,
                generator=generator,
            ),
        )

    def get_dataloader(self, train: bool) -> torch.utils.data.DataLoader[object]:
        return self._loader(self.train if train else self.val, train)

    def _get_test_dataloader(self) -> torch.utils.data.DataLoader[object]:
        return self._loader(self.test)


class WikiText103BertHierarchical(_WikiTextBertHierarchical):
    _subset = "wikitext-103-raw-v1"


class WikiText2BertHierarchical(_WikiTextBertHierarchical):
    _subset = "wikitext-2-raw-v1"
