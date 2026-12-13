from collections.abc import Iterable
from functools import cached_property

from emperor.datasets.text._corpus import PennTreebankSource, TextCorpus

from ._causal import CausalLanguageModeling


class PennTreebank(CausalLanguageModeling):
    vocab_size = 10000
    num_classes = vocab_size
    flattened_input_dim = vocab_size

    @cached_property
    def _corpus(self) -> TextCorpus:
        return TextCorpus(self.root, PennTreebankSource, self.tokenizer)

    def prepare_data(self) -> None:
        self._corpus.prepare()

    def _dataset(self, split: str) -> Iterable[str]:
        return self._corpus.tokens(split)
