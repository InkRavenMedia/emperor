"""Raw WikiText article windows cached as memory-mapped Arrow records."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from emperor.datasets._base import DataModule
from emperor.datasets.text._raw_wikitext import WikiTextSplit

if TYPE_CHECKING:
    from emperor.datasets.text._raw_wikitext import CachedRows, RawText
from emperor.transformer.hierarchical import (
    HierarchicalLanguageModelBatch,
    HierarchicalTextCodec,
)


class WikiText103Hierarchical(DataModule):
    """No vocabulary binding; labels are 256 byte values including reserved EOW and EOS."""

    flattened_input_dim = 256
    num_classes = 256
    sequence_length = 35
    hierarchical_language_model_flag = True

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 35,
        max_token_bytes: int = 64,
        root: str = "data",
        num_workers: int = 4,
        drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__(root=root, num_workers=num_workers)
        for name, value in (
            ("batch_size", batch_size),
            ("sequence_length", sequence_length),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        HierarchicalTextCodec(max_token_bytes)
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.max_token_bytes = max_token_bytes
        self.drop_last = drop_last
        self.seed = seed

    def _dataset(self, split: str) -> RawText:
        return WikiTextSplit.load("wikitext-103-raw-v1", split, self.root)

    def prepare_data(self) -> None:
        for split in ("train", "validation", "test"):
            self._dataset(split)

    @staticmethod
    def articles(rows: Iterable[Mapping[str, str]]) -> Iterator[str]:
        pieces: list[str] = []
        has_content = False
        for row in rows:
            text = row["text"]
            if WikiTextSplit.is_article_heading(text) and has_content:
                yield "".join(pieces)
                pieces = []
                has_content = False
            pieces.append(text)
            has_content = has_content or bool(text.strip())
        if pieces:
            yield "".join(pieces)

    @staticmethod
    def _windows(
        source: Iterable[Mapping[str, str]], sequence_length: int, max_token_bytes: int
    ) -> Iterator[Mapping[str, object]]:
        codec = HierarchicalTextCodec(max_token_bytes)
        for article in WikiText103Hierarchical.articles(source):
            yield from codec.training_windows(article, sequence_length)

    def _build_split(self, split: str) -> CachedRows[Mapping[str, object]]:
        source = WikiTextSplit(self._dataset(split))
        identity = f"hat-raw-v2:{split}:{source.fingerprint}:{self.sequence_length}:{self.max_token_bytes}"
        arrow = import_module("datasets")
        return source.cached_rows(
            self._windows,
            options={
                "sequence_length": self.sequence_length,
                "max_token_bytes": self.max_token_bytes,
            },
            schema={
                "context_texts": arrow.Sequence(arrow.Value("string")),
                "target_texts": arrow.Sequence(arrow.Value("string")),
                "bos_mask": arrow.Sequence(arrow.Value("bool")),
            },
            identity=identity,
            cache_dir=Path(self.root) / "hierarchical_windows",
        )

    def _setup_fit(self) -> None:
        self.train = self._build_split("train")
        self.val = self._build_split("validation")

    def _setup_validate(self) -> None:
        self.val = self._build_split("validation")

    def _setup_test(self) -> None:
        self.test = self._build_split("test")

    def _loader(
        self, data: CachedRows[Mapping[str, object]], train: bool = False
    ) -> torch.utils.data.DataLoader[object]:
        return torch.utils.data.DataLoader(
            data,
            batch_size=self.batch_size,
            shuffle=train and len(data) > 0,
            num_workers=self.num_workers,
            drop_last=self.drop_last if train else False,
            collate_fn=HierarchicalLanguageModelBatch.collate,
            generator=torch.Generator().manual_seed(self.seed)
            if train and self.seed is not None
            else None,
        )

    def get_dataloader(self, train: bool) -> torch.utils.data.DataLoader[object]:
        return self._loader(self.train if train else self.val, train)

    def _get_test_dataloader(self) -> torch.utils.data.DataLoader[object]:
        return self._loader(self.test)
