from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.attention._config import DynamicConvolutionConfig
from emperor.attention._token_mixer import LearnedTokenMixer
from emperor.attention._variants.dynamic_convolution.validation import (
    DynamicConvolutionValidator,
)


class DynamicConvolution(LearnedTokenMixer):
    """Predict per-token temporal taps shared within each channel group."""

    VALIDATOR = DynamicConvolutionValidator
    generator_model: nn.Module

    def _build_mixer(self) -> None:
        super()._build_mixer()
        cfg = cast(DynamicConvolutionConfig, self.cfg)
        self.num_heads = cast(int, cfg.num_heads)
        self.kernel_size = 3 if cfg.kernel_size is None else cfg.kernel_size
        self.valid_taps_only = cfg.valid_taps_only_flag is True
        left = (
            self.kernel_size - 1
            if self.causal_attention_mask_flag
            else self.kernel_size // 2
        )
        self.padding = (left, self.kernel_size - 1 - left)

    def _mix(
        self, tokens: Tensor, excluded: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        state = self._projection_state(excluded)
        generated = self._project(tokens, self.generator_model, state)
        logits = torch.unflatten(generated, -1, (self.num_heads, self.kernel_size))
        weights = self.__normalize_taps(logits, excluded)
        padded = F.pad(tokens, (0, 0, *self.padding))
        windows = torch.unflatten(
            padded.unfold(1, self.kernel_size, 1), 2, (self.num_heads, -1)
        )
        # A flattened batched matmul would save a contiguous copy of every
        # overlapping window for backward. Preserve the padded storage view.
        mixed = (windows * weights.unsqueeze(-2)).sum(dim=-1)
        output = self._project(mixed.flatten(2), self.output_model, state)
        return output, state.auxiliary_loss

    def __normalize_taps(self, logits: Tensor, excluded: Tensor | None) -> Tensor:
        # Keep every predicted tap through softmax, including when K exceeds T.
        if not self.valid_taps_only:
            return logits.softmax(dim=-1)
        valid = (
            logits.new_ones((1, logits.size(1)), dtype=torch.bool)
            if excluded is None
            else ~excluded
        )
        taps = F.pad(valid, self.padding).unfold(1, self.kernel_size, 1).unsqueeze(2)
        restricted = logits.masked_fill(~taps, -torch.inf)
        safe = restricted.masked_fill(~taps.any(dim=-1, keepdim=True), 0)
        return safe.softmax(dim=-1).masked_fill(~taps, 0)
