import pytest

from emperor.datasets._vocabulary import basic_english_tokenizer, build_vocabulary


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
