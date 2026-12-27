from collections.abc import Callable, Mapping, Sequence

import torch
from torch.utils.data import Dataset

from emperor.datasets._vocabulary import Tokenizer, Vocabulary
from emperor.datasets.text._paired import PairedTextAdapter
from emperor.datasets.text._rows import RowProvider
from emperor.datasets.text._validation import SummarizationValidator

SummaryRow = Mapping[str, str]
_SummaryItem = tuple[torch.Tensor, torch.Tensor]


class _SummarizationDataset(Dataset[_SummaryItem]):
    def __init__(
        self,
        rows: Sequence[SummaryRow],
        tokenizer: Tokenizer,
        vocab: Vocabulary,
        texts: Callable[[SummaryRow], tuple[str, str]],
        input_length: int,
        summary_length: int,
    ) -> None:
        self.samples = rows
        self.tokenizer = tokenizer
        self.vocab = vocab
        self._texts = texts
        self.input_length = input_length
        self.summary_length = summary_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> _SummaryItem:
        document, summary = self._texts(self.samples[index])
        return self._encode(document, self.input_length), self._encode(
            summary, self.summary_length
        )

    def _encode(self, text: str, length: int) -> torch.Tensor:
        words = self.tokenizer(text)[: length - 2]
        tokens = [self.vocab["<bos>"], *self.vocab(words), self.vocab["<eos>"]]
        padding = [self.vocab["<pad>"]] * (length - len(tokens))
        return torch.tensor(tokens + padding, dtype=torch.long)


class SummarizationAdapter(PairedTextAdapter[SummaryRow]):
    VALIDATOR = SummarizationValidator

    vocab_size: int = 50000
    num_classes: int = vocab_size
    _max_tokens = vocab_size
    _specials = ("<unk>", "<pad>", "<bos>", "<eos>")

    def __init__(
        self,
        batch_size: int,
        provider: RowProvider[SummaryRow],
        input_length: int,
        summary_length: int,
    ) -> None:
        self.VALIDATOR.validate_token_boundaries(input_length, summary_length)
        super().__init__(batch_size, provider)
        self._input_length = input_length
        self.summary_length = summary_length

    def _class_count(self, vocab: Vocabulary) -> int:
        return len(vocab)

    def _build_dataset(
        self, rows: Sequence[SummaryRow], vocab: Vocabulary
    ) -> _SummarizationDataset:
        return _SummarizationDataset(
            rows,
            self.tokenizer,
            vocab,
            self._texts,
            self._input_length,
            self.summary_length,
        )
