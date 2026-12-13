from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.datasets.text._bert_vocabulary import BertSpecialTokenIds


@dataclass(frozen=True)
class MaskedTokenWindows:
    sequence_length: int
    special_token_ids: BertSpecialTokenIds
    add_special_tokens: bool = True

    def __post_init__(self) -> None:
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        if self.add_special_tokens and self.sequence_length < 3:
            raise ValueError(
                "sequence_length must be at least 3 when adding [CLS] and [SEP]."
            )

    def pack(self, token_ids: Sequence[int] | Tensor) -> Tensor:
        tokens: Sequence[int] = (
            [int(token) for token in token_ids]
            if isinstance(token_ids, Tensor)
            else token_ids
        )

        content_length = (
            self.sequence_length - 2
            if self.add_special_tokens
            else self.sequence_length
        )
        windows: list[list[int]] = []
        for start in range(0, len(tokens), content_length):
            chunk = list(tokens[start : start + content_length])
            if self.add_special_tokens:
                window = [
                    self.special_token_ids.cls,
                    *chunk,
                    self.special_token_ids.sep,
                ]
            else:
                window = chunk
            window.extend(
                [self.special_token_ids.pad] * (self.sequence_length - len(window))
            )
            windows.append(window)

        if not windows:
            return torch.empty((0, self.sequence_length), dtype=torch.long)
        return torch.tensor(windows, dtype=torch.long)
