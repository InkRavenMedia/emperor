"""Raw, case-preserving WikiText splits and their disk-backed Arrow caches."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

_Record = TypeVar("_Record")

if TYPE_CHECKING:
    from collections.abc import Sized
    from typing import Protocol

    from torch.utils.data import Dataset

    RawText = Iterable[Mapping[str, str]]

    class CachedRows(Dataset[_Record], Sized):
        """Map-style Arrow rows accepted by DataLoader."""

    class _RawLoader(Protocol):
        def __call__(
            self, path: str, subset: str, *, split: str, cache_dir: str
        ) -> RawText: ...


@dataclass(frozen=True)
class WikiTextSplit:
    """Attach generated Arrow rows to the identity of their original split."""

    source: RawText

    @staticmethod
    def load(subset: str, split: str, root: str) -> RawText:
        load_dataset: _RawLoader = import_module("datasets").load_dataset
        return load_dataset(
            "Salesforce/wikitext", subset, split=split, cache_dir=str(root)
        )

    @property
    def fingerprint(self) -> str:
        """Hugging Face stores the cache identity in Dataset._fingerprint."""
        fingerprint: object = getattr(self.source, "_fingerprint", None)
        if not isinstance(fingerprint, str):
            raise ValueError("A raw WikiText split must have an Arrow fingerprint.")
        return fingerprint

    def cached_rows(
        self,
        generate: Callable[..., Iterator[_Record]],
        *,
        options: Mapping[str, int],
        schema: Mapping[str, object],
        identity: str,
        cache_dir: Path,
    ) -> CachedRows[_Record]:
        arrow = import_module("datasets")
        features = arrow.Features(schema)
        try:
            return arrow.Dataset.from_generator(
                generate,
                gen_kwargs={"source": self.source, **options},
                features=features,
                fingerprint=hashlib.sha256(identity.encode()).hexdigest(),
                cache_dir=str(cache_dir),
                keep_in_memory=False,
            )
        except ValueError:
            # Arrow's split reader rejects a generated split with no records.
            # Confirm emptiness before handling it, without scanning cached inputs.
            if next(generate(source=self.source, **options), None) is not None:
                raise
            return arrow.Dataset.from_dict(
                {column: [] for column in schema}, features=features
            )

    @staticmethod
    def is_article_heading(text: str) -> bool:
        # A level-one heading starts a document. Subsections use repeated equals.
        return re.fullmatch(r"=\s+[^=\s].*?\s+=", text.strip()) is not None
