from collections.abc import Iterable, Mapping

from emperor.datasets.text._rows import RowProvider

from ._causal import CausalLanguageModeling

_SPLIT_INSTRUCTIONS = {
    "train": "train[:98%]",
    "valid": "train[98%:99%]",
    "test": "train[99%:]",
}


class OpenWebText(CausalLanguageModeling):
    vocab_size = 50_257
    num_classes = vocab_size
    flattened_input_dim = vocab_size
    _vocabulary_limit = vocab_size

    def _dataset(self, split: str) -> Iterable[str]:
        try:
            instruction = _SPLIT_INSTRUCTIONS[split]
        except KeyError as exc:
            raise ValueError(f"Unsupported OpenWebText split: {split!r}.") from exc
        source = RowProvider[Mapping[str, str]]("Skylion007/openwebtext")
        return (row["text"] for row in source.load(instruction, cache_dir=self.root))
