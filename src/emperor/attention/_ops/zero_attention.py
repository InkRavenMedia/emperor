"""Private zero-attention operations."""

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )


class ZeroAttention:
    def __init__(self, cfg: "MultiHeadAttentionConfig") -> None:
        self.cfg = cfg
        self.batch_size = cast(int, cfg.batch_size)
        self.num_heads = cast(int, cfg.num_heads)
        self.zero_attention_flag = self.cfg.zero_attention_flag

    def add_zero_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        if not self.zero_attention_flag:
            return attention_inputs

        runtime_layout = attention_inputs.runtime_layout
        updated_runtime_layout = self.__extend_runtime_layout(runtime_layout)
        return replace(
            attention_inputs,
            key=self.__concatenate_zeros_tensor(
                attention_inputs.key,
                runtime_layout,
            ),
            value=self.__concatenate_zeros_tensor(
                attention_inputs.value,
                runtime_layout,
            ),
            key_padding_mask=self.__pad_mask(attention_inputs.key_padding_mask),
            attention_mask=self.__pad_mask(attention_inputs.attention_mask),
            runtime_layout=updated_runtime_layout,
        )

    def __concatenate_zeros_tensor(
        self,
        tensor: Tensor,
        runtime_layout: "AttentionRuntimeLayout | None" = None,
    ) -> Tensor:
        head_dim = tensor.size(-1)
        zero_attention_shape = (self._get_branch_count(runtime_layout), 1, head_dim)
        zeros_tensor = tensor.new_zeros(zero_attention_shape)
        return torch.cat([tensor, zeros_tensor], dim=1)

    def _get_branch_count(
        self, runtime_layout: "AttentionRuntimeLayout | None" = None
    ) -> int:
        batch_size = (
            runtime_layout.batch_size if runtime_layout is not None else self.batch_size
        )
        return batch_size * self.num_heads

    @staticmethod
    def __pad_mask(mask: Tensor | None) -> Tensor | None:
        if mask is None:
            return None
        zero_attention_padding = (0, 1)
        return F.pad(mask, zero_attention_padding)

    @staticmethod
    def __extend_runtime_layout(
        runtime_layout: "AttentionRuntimeLayout | None",
    ) -> "AttentionRuntimeLayout | None":
        if runtime_layout is None:
            return None
        return runtime_layout.with_source_extension()
