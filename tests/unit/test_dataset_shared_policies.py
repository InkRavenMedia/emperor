from unittest.mock import patch

import pytest
import torch
from torch.utils.data import TensorDataset

from emperor.datasets._base import DataModule
from emperor.datasets._vocabulary import Vocabulary
from emperor.datasets.image.classification import Mnist
from emperor.datasets.text._masking_randomness import MaskingRandomness


def test_grayscale_visualization_keeps_batch_and_both_spatial_axes():
    images = torch.arange(24).reshape(2, 1, 3, 4)
    with patch("emperor.datasets._base.ImageGrid.show", autospec=True) as render:
        Mnist(batch_size=2).visualize((images, torch.tensor([2, 3])))
    torch.testing.assert_close(render.call_args.args[1], images[:, 0])


def test_real_vocabulary_preserves_frequency_ties_and_capped_unknowns():
    tokenize = Vocabulary.basic_english_tokenizer()
    texts = ("Blue red red", "green red yellow")
    vocab = Vocabulary.from_tokens(
        (tokenize(text) for text in texts), specials=("<unk>", "<pad>"), max_tokens=4
    )
    assert vocab.get_stoi() == {"<unk>": 0, "<pad>": 1, "red": 2, "blue": 3}
    assert vocab(["red", "green", "unseen"]) == [2, 0, 0]
    assert vocab.lookup_token(3) == "blue"
    assert len(vocab) == 4


def test_vocabulary_cannot_lose_or_duplicate_specials():
    with pytest.raises(ValueError, match="unique"):
        Vocabulary.from_tokens([], specials=["<unk>", "<unk>"])
    with pytest.raises(ValueError, match="unknown"):
        Vocabulary.from_tokens([], specials=["<pad>"])
    with pytest.raises(ValueError, match="accommodate"):
        Vocabulary.from_tokens([], specials=["<unk>", "<pad>"], max_tokens=1)
    vocab = Vocabulary.from_tokens(
        [["a"]], specials=["[PAD]", "[UNK]"], unknown_token="[UNK]", max_tokens=2
    )
    assert vocab(["[PAD]", "a", "missing"]) == [0, 1, 1]


@pytest.fixture
def module() -> DataModule:
    data = DataModule(num_workers=0)
    data.batch_size = 4
    return data


@pytest.mark.parametrize("size", [0, 1, 3, 4, 5])
def test_evaluation_keeps_every_row_in_source_order(module: DataModule, size: int):
    data = TensorDataset(torch.arange(size))
    loader = module.standard_loader(data, train=False)
    assert [sample.item() for (batch,) in loader for sample in batch] == list(
        range(size)
    )


def test_explicit_zero_seed_repeats_shuffled_training_batches(module: DataModule):
    def order():
        data = TensorDataset(torch.arange(13))
        loader = module.standard_loader(data, train=True, seed=0)
        return torch.cat([batch for (batch,) in loader])

    first = order()
    assert len(first) == 12
    torch.testing.assert_close(first, order())


def test_empty_training_has_no_batches(module: DataModule):
    loader = module.standard_loader(TensorDataset(torch.empty(0)), train=True)
    assert loader.drop_last
    assert list(loader) == []


def test_reject_invalid_geometry_before_reading_sources():
    from emperor.datasets.image.captioning._flickr8k import Flickr8k
    from emperor.datasets.multimodal.vqa._gqa import GQA
    from emperor.datasets.text.ner._conll2003 import CoNLL2003
    from emperor.datasets.text.nli._snli import SNLI
    from emperor.datasets.text.question_answering._squad_v1 import SQuADv1
    from emperor.datasets.text.similarity._stsb import STSb
    from emperor.datasets.text.summarization._xsum import XSum

    for adapter, kwargs in [
        (Flickr8k, {"sequence_length": 0}),
        (GQA, {"num_answer_classes": -1}),
        (CoNLL2003, {"sequence_length": 0}),
        (SNLI, {"batch_size": 0}),
        (SNLI, {"sequence_length": 0}),
        (SQuADv1, {"question_length": 0}),
        (STSb, {"sequence_length": 0}),
        (XSum, {"document_length": 1}),
        (XSum, {"summary_length": 0}),
    ]:
        with pytest.raises(ValueError):
            adapter(**kwargs)
    with pytest.raises(RuntimeError, match="setup"):
        Flickr8k()._text_labels([1])


def test_masking_stream_rejection_is_atomic_and_uses_the_subclass_validator():
    class StrictSeed(MaskingRandomness.VALIDATOR):
        @staticmethod
        def validate_stream_seed(name, kind, actual_seed, expected_seed):
            if (name, kind) == ("test", "masking"):
                raise RuntimeError("rejected last stream")

    class StrictMasking(MaskingRandomness):
        VALIDATOR = StrictSeed

    target = StrictMasking(73)
    before = target.state_dict()
    incoming = MaskingRandomness(84).state_dict()
    with pytest.raises(RuntimeError, match="rejected last stream"):
        target.load_state_dict(incoming)
    torch.testing.assert_close(target.state_dict(), before, rtol=0, atol=0)
    torch.testing.assert_close(
        incoming, MaskingRandomness(84).state_dict(), rtol=0, atol=0
    )
