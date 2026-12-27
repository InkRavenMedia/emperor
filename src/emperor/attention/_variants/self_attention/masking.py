from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch

from emperor.attention._ops.masking import Mask

if TYPE_CHECKING:
    from emperor.attention._config import SelfAttentionConfig
    from emperor.attention._runtime import MultiHeadAttentionInputs


class WindowMask(Mask):
    """Dense visibility control. Global queries and keys take the union with local edges."""

    cfg: "SelfAttentionConfig"

    def prepare_attention_masks(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> "MultiHeadAttentionInputs":
        inputs = super().prepare_attention_masks(attention_inputs)
        positions = torch.arange(inputs.query.shape[0], device=inputs.query.device)
        radius = min(cast(int, self.cfg.window_radius), inputs.query.shape[0])
        outside = (positions[:, None] - positions).abs() > radius
        if self.cfg.global_positions:
            global_tokens = torch.zeros_like(positions, dtype=torch.bool)
            for index in self.cfg.global_positions:
                global_tokens |= positions == index
            outside &= ~(global_tokens[:, None] | global_tokens)
        mask = inputs.attention_mask
        if mask is None:
            mask = inputs.query.new_zeros(outside.shape)
        return replace(inputs, attention_mask=mask.masked_fill(outside, -torch.inf))
