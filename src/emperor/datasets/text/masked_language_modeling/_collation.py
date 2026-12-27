from collections.abc import Sequence
from typing import cast

import torch
from torch import Tensor

from emperor.datasets.text._bert_vocabulary import BertSpecialTokenIds
from emperor.datasets.text._masked_token_policy import MaskedTokenPolicy
from emperor.datasets.text.masked_language_modeling._validation import (
    MaskedTokenBatchValidator,
)


class MaskedLanguageModelingCollator:
    VALIDATOR = MaskedTokenBatchValidator

    def __init__(
        self,
        special_token_ids: BertSpecialTokenIds,
        vocab_size: int,
        mlm_probability: float = 0.15,
        mask_replace_probability: float = 0.8,
        random_replace_probability: float = 0.1,
        ignore_index: int = -100,
        generator: torch.Generator | None = None,
    ) -> None:
        self.masked_token_policy = MaskedTokenPolicy(
            special_token_ids=special_token_ids,
            vocab_size=vocab_size,
            mlm_probability=mlm_probability,
            mask_replace_probability=mask_replace_probability,
            random_replace_probability=random_replace_probability,
            ignore_index=ignore_index,
            generator=generator,
        )

    def __call__(
        self, batch: Tensor | Sequence[object]
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.masked_token_policy(self._stack_batch(batch))

    def _stack_batch(self, batch: Tensor | Sequence[object]) -> Tensor:
        if isinstance(batch, Tensor):
            token_ids = batch
        else:
            self.VALIDATOR.validate_nonempty_batch(batch)
            samples: list[Tensor] = []
            for sample in batch:
                if isinstance(sample, Tensor):
                    samples.append(sample)
                else:
                    self.VALIDATOR.validate_single_tensor_sample(sample)
                    samples.append(cast(Sequence[Tensor], sample)[0])
            token_ids = torch.stack(samples)

        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        self.VALIDATOR.validate_token_tensor_rank(token_ids)
        return token_ids.long()
