import pytest
import torch
from torch.utils.data import TensorDataset

from emperor.datasets._loading import standard_loader
from emperor.datasets._vocabulary import basic_english_tokenizer, build_vocabulary
from emperor.datasets.image.classification import Mnist


def test_grayscale_visualization_keeps_batch_and_both_spatial_axes(monkeypatch):
    captured = []
    monkeypatch.setattr(
        "emperor.datasets._base.show_images",
        lambda images, *args, **kwargs: captured.append(images),
    )
    images = torch.arange(24).reshape(2, 1, 3, 4)
    Mnist(batch_size=2).visualize((images, torch.tensor([2, 3])))
    torch.testing.assert_close(captured[0], images[:, 0])


def test_real_vocabulary_preserves_frequency_ties_and_capped_unknowns():
    tokenize = basic_english_tokenizer()
    texts = ("Blue red red", "green red yellow")
    vocab = build_vocabulary(
        (tokenize(text) for text in texts), specials=("<unk>", "<pad>"), max_tokens=4
    )
    assert vocab.get_stoi() == {"<unk>": 0, "<pad>": 1, "red": 2, "blue": 3}
    assert vocab(["red", "green", "unseen"]) == [2, 0, 0]
    assert vocab.lookup_token(3) == "blue"
    assert len(vocab) == 4


def test_vocabulary_cannot_lose_or_duplicate_specials():
    with pytest.raises(ValueError, match="unique"):
        build_vocabulary([], specials=["<unk>", "<unk>"])
    with pytest.raises(ValueError, match="unknown"):
        build_vocabulary([], specials=["<pad>"])
    with pytest.raises(ValueError, match="accommodate"):
        build_vocabulary([], specials=["<unk>", "<pad>"], max_tokens=1)
    vocab = build_vocabulary(
        [["a"]], specials=["[PAD]", "[UNK]"], unknown_token="[UNK]", max_tokens=2
    )
    assert vocab(["[PAD]", "a", "missing"]) == [0, 1, 1]


@pytest.mark.parametrize("size", [0, 1, 3, 4, 5])
def test_evaluation_keeps_every_row_in_source_order(size):
    data = TensorDataset(torch.arange(size))
    loader = standard_loader(data, batch_size=4, num_workers=0, train=False)
    assert [sample.item() for (batch,) in loader for sample in batch] == list(
        range(size)
    )


def test_explicit_zero_seed_repeats_shuffled_training_batches():
    def order():
        data = TensorDataset(torch.arange(13))
        loader = standard_loader(data, batch_size=4, num_workers=0, train=True, seed=0)
        return torch.cat([batch for (batch,) in loader])

    first = order()
    assert len(first) == 12
    torch.testing.assert_close(first, order())


def test_empty_training_has_no_batches():
    loader = standard_loader(
        TensorDataset(torch.empty(0)), batch_size=4, num_workers=0, train=True
    )
    assert loader.drop_last
    assert list(loader) == []
