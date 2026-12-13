"""Cross-family checks for text adapters that permit validation before fitting."""

import pickle
from unittest.mock import patch

import pytest
import torch

from emperor.datasets.text.nli._multi_nli import MultiNLI
from emperor.datasets.text.nli._snli import SNLI
from emperor.datasets.text.question_answering._squad_v1 import SQuADv1
from emperor.datasets.text.question_answering._squad_v2 import SQuADv2
from emperor.datasets.text.similarity._stsb import STSb
from emperor.datasets.text.summarization._cnn_dailymail import CnnDailyMail
from emperor.datasets.text.summarization._xsum import XSum


def _rows(*source: str, split: str):
    token = "training" if split == "train" else "unseen"
    text = f"answer {token}"
    match source[0]:
        case "squad" | "squad_v2":
            row = {
                "context": text,
                "question": "which answer",
                "answers": {"answer_start": [0], "text": ["answer"]},
            }
        case "glue":
            row = {"sentence1": text, "sentence2": "answer", "label": 2.5}
        case "xsum":
            row = {"document": text, "summary": "answer"}
        case "cnn_dailymail":
            row = {"article": text, "highlights": "answer"}
        case "snli" | "multi_nli":
            row = {"premise": text, "hypothesis": "answer", "label": 0}
        case _:
            raise AssertionError(source)
    return [row] * (4 if split == "train" else 3)


@pytest.mark.parametrize(
    "adapter", [SNLI, MultiNLI, SQuADv1, SQuADv2, STSb, CnnDailyMail, XSum]
)
def test_first_fit_replaces_validation_schema_and_rebinds_both_splits(adapter):
    data = adapter(batch_size=2)
    data.num_workers = 0
    reference = adapter(batch_size=2)
    with patch("datasets.load_dataset", side_effect=_rows):
        data.setup("validate")
        provisional = data.vocab
        assert provisional["unseen"] != provisional["<unk>"]
        assert provisional["training"] == provisional["<unk>"]
        data.setup("fit")
        reference.setup("fit")
        training = data.vocab
        assert training is not provisional
        assert training.get_stoi() == reference.vocab.get_stoi()
        assert training["training"] != training["<unk>"]
        assert training["unseen"] == training["<unk>"]
        assert data.resolved_metadata == reference.resolved_metadata
        assert data.resolved_metadata.vocab_size == len(training)
        for stage in ("validate", "fit", None):
            data.setup(stage)
            assert data.vocab is training
            torch.testing.assert_close(data.train[0], reference.train[0])
            torch.testing.assert_close(data.val[0], reference.val[0])
            assert data.train_dataloader().drop_last
            batches = list(data.val_dataloader())
            assert [len(batch[0]) for batch in batches] == [2, 1]
            assert training["<unk>"] in batches[1][0]


@pytest.mark.parametrize("adapter", [SNLI, MultiNLI, STSb])
def test_sentence_pair_worker_round_trip_preserves_inputs_and_targets(
    adapter: type[SNLI] | type[MultiNLI] | type[STSb],
) -> None:
    data = adapter(batch_size=2)
    with patch("datasets.load_dataset", side_effect=_rows):
        data.setup("fit")
    restored = pickle.loads(pickle.dumps(data.train))
    torch.testing.assert_close(restored[0], data.train[0])


def test_row_provider_reads_a_local_hugging_face_split(tmp_path):
    from emperor.datasets.text._rows import RowProvider

    directory = tmp_path / "source"
    directory.mkdir()
    (directory / "train.jsonl").write_text('{"word": "alpha"}\n{"word": "beta"}\n')
    (directory / "validation.jsonl").write_text('{"word": "unseen"}\n')
    source = RowProvider[dict[str, str]](str(directory))
    rows = source.load("train", cache_dir=str(tmp_path / "cache"))
    assert [row["word"] for row in rows] == ["alpha", "beta"]
    assert rows[1] == {"word": "beta"}
