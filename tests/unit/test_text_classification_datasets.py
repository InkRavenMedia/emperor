"""Use torchtext's actual file layout, tokenizer and vocabulary on tiny corpora."""

import io
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from emperor.datasets.text.classification._ag_news import AgNews
from emperor.datasets.text.classification._dbpedia import DBpedia
from emperor.datasets.text.classification._imdb import IMDB
from emperor.datasets.text.classification._yelp_review_full import YelpReviewFull

_DOWNLOAD = "torchtext.datasets.text_classification.download_from_url"
_IMDB = "torchtext.datasets.IMDB.download"


def _csv_archive(path: Path, train: str, test: str) -> Path:
    archive = path / "corpus.tar.gz"
    with tarfile.open(archive, "w:gz") as data:
        for split, rows in (("train", train), ("test", test)):
            member = tarfile.TarInfo(f"data/{split}.csv")
            member.size = len(rows.encode())
            data.addfile(member, io.BytesIO(rows.encode()))
    return archive


def _reviews(path: Path) -> Path:
    for split, reviews in [
        ("train", ("Alpha beta", "gamma delta")),
        ("test", ("alpha unseen", "delta beta")),
    ]:
        for label, text in zip(("pos", "neg"), reviews, strict=True):
            folder = path / split / label
            folder.mkdir(parents=True)
            (folder / "review.txt").write_text(text)
    return path


@pytest.mark.parametrize(
    ("adapter", "labels", "names"),
    [
        (AgNews, [0, 3], ["World", "Sci/Tech"]),
        (DBpedia, [0, 13], ["Company", "Written Work"]),
        (YelpReviewFull, [0, 4], ["1 star", "5 stars"]),
        (IMDB, [1, 0], ["positive", "negative"]),
    ],
)
def test_real_source_labels_and_training_schema(tmp_path, adapter, labels, names):
    if adapter is IMDB:
        target = _IMDB
        path = _reviews(tmp_path)
        validation_labels = labels
    else:
        target = _DOWNLOAD
        last = labels[-1] + 1
        path = _csv_archive(
            tmp_path,
            f'1,"Alpha","beta"\n{last},gamma delta\n',
            f"{last},alpha unseen\n1,delta beta\n",
        )
        validation_labels = labels[::-1]
    dataset = adapter(batch_size=2, sequence_length=5)
    dataset.root = str(tmp_path)
    dataset.num_workers = 0
    with patch(target, return_value=str(path)) as download:
        dataset.prepare_data()
        download.assert_called_once()
        dataset.setup("validate")
        vocab = dataset.vocab
        assert vocab.lookup_token(2) == "alpha"
        dataset.setup("fit")
        assert dataset.vocab is vocab
    inputs, train_labels = dataset.train.tensors
    assert inputs.shape == (2, 5)
    assert inputs.dtype == train_labels.dtype == torch.long
    torch.testing.assert_close(train_labels, torch.tensor(labels))
    assert next(iter(dataset.train_dataloader()))[0].shape == (2, 5)
    assert (
        dataset.resolved_metadata.vocab_size
        == dataset.resolved_metadata.flattened_input_dim
        == len(vocab)
        == 6
    )
    assert dataset.resolved_metadata.num_classes == dataset.num_classes
    assert dataset._text_labels(labels) == names
    assert isinstance(dataset.train_dataloader().sampler, RandomSampler)
    dataset.batch_size = 3
    assert isinstance(dataset.val_dataloader().sampler, SequentialSampler)
    val_inputs, targets = next(iter(dataset.val_dataloader()))
    torch.testing.assert_close(targets, torch.tensor(validation_labels))
    torch.testing.assert_close(
        val_inputs, torch.tensor([[2, 0, 1, 1, 1], [4, 3, 1, 1, 1]])
    )
    with (
        patch(target, side_effect=RuntimeError("unavailable")),
        pytest.raises(RuntimeError, match="unavailable"),
    ):
        failed = adapter()
        failed.root = str(tmp_path)
        failed.setup("validate")


def test_empty_validation_and_invalid_geometry(tmp_path):
    with pytest.raises(ValueError):
        AgNews(sequence_length=0)
    with pytest.raises(ValueError):
        IMDB(batch_size=0)
    dataset = AgNews(sequence_length=1)
    dataset.root = str(tmp_path)
    dataset.num_workers = 0
    with patch(
        _DOWNLOAD, return_value=str(_csv_archive(tmp_path, "1,word more\n", ""))
    ):
        dataset.setup()
    assert dataset.train.tensors[0].shape == (1, 1)
    assert dataset.val.tensors[0].shape == (0, 1)
    assert list(dataset.val_dataloader()) == []


def test_required_split_must_be_present(tmp_path):
    archive = tmp_path / "empty.tar"
    with tarfile.open(archive, "w"):
        pass
    with (
        patch(_DOWNLOAD, return_value=str(archive)),
        pytest.raises(FileNotFoundError, match="train.csv"),
    ):
        dataset = AgNews()
        dataset.root = str(tmp_path)
        dataset.setup()
