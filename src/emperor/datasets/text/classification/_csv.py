"""Read the original torchtext classification archives before numericalization."""

import csv
import tarfile
from collections.abc import Iterator, Mapping
from importlib import import_module
from io import TextIOWrapper
from pathlib import Path

from emperor.datasets.text.classification._adapter import ClassificationAdapter


class CsvClassification(ClassificationAdapter):
    _source_name: str

    def _acquire(self) -> Path:
        provider = import_module("torchtext.datasets.text_classification")
        urls: Mapping[str, str] = provider.URLS
        Path(self.root).mkdir(parents=True, exist_ok=True)
        return Path(provider.download_from_url(urls[self._source_name], root=self.root))

    def _rows(self, source: Path, split: str) -> Iterator[tuple[int, str]]:
        with tarfile.open(source) as archive:
            for member in archive:
                if not member.isfile() or Path(member.name).name != f"{split}.csv":
                    continue
                stream = archive.extractfile(member)
                assert stream is not None
                with TextIOWrapper(stream, encoding="utf-8", newline="") as rows:
                    for label, *fields in csv.reader(rows):
                        yield int(label) - 1, " ".join(fields)
                return
        raise FileNotFoundError(f"{split}.csv missing from {source}")
