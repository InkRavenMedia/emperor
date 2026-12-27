from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.attention._memory.masking import GroupedMemoryMask
from emperor.attention._runtime import AttentionRuntimeLayout
from emperor.attention._shape_validation import AttentionValidatorBase

if TYPE_CHECKING:
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._runtime import MultiHeadAttentionInputs


class Mask:
    VALIDATOR = AttentionValidatorBase

    def __init__(self, cfg: MultiHeadAttentionConfig, *, query_offset: int = 0) -> None:
        self.query_offset = query_offset
        self.cfg = cfg
        self.num_heads = cast(int, cfg.num_heads)
        self.target_dtype = self.cfg.target_dtype
        self.causal_attention_mask_flag = bool(cfg.causal_attention_mask_flag)
        self.source_memory_flag = bool(cfg.source_memory_flag)
        self.grouped_memory_mask = (
            GroupedMemoryMask(self.cfg.source_memory_config, num_heads=self.num_heads)
            if self.source_memory_flag and self.cfg.source_memory_config is not None
            else None
        )

    def prepare_attention_masks(
        self,
        attention_inputs: MultiHeadAttentionInputs,
    ) -> MultiHeadAttentionInputs:
        query = attention_inputs.query
        runtime_layout = attention_inputs.runtime_layout
        self.VALIDATOR.validate_attention_mask_preparation_runtime_layout(
            runtime_layout
        )
        runtime_layout = cast(AttentionRuntimeLayout, runtime_layout)
        self._validate_mask_shapes(
            attention_inputs.key_padding_mask,
            attention_inputs.attention_mask,
            runtime_layout,
        )
        key_padding_mask = self._canonical_mask(
            attention_inputs.key_padding_mask, "key_padding_mask", query
        )
        attention_mask = self._canonical_mask(
            attention_inputs.attention_mask, "attention_mask", query
        )
        attention_mask = self.__resolve_causal_attention_mask(
            attention_mask, runtime_layout, query
        )
        self.VALIDATOR.validate_attention_mask_for_required_causal_mask(
            attention_mask, self.causal_attention_mask_flag
        )
        if (
            attention_inputs.key_padding_mask is not None
            and attention_inputs.key_padding_mask.is_floating_point()
        ):
            self.VALIDATOR.validate_finite_bias(key_padding_mask)
        if (
            attention_inputs.attention_mask is not None
            and attention_inputs.attention_mask.is_floating_point()
        ):
            self.VALIDATOR.validate_finite_bias(attention_mask)
            if (
                attention_inputs.key_padding_mask is not None
                and attention_inputs.key_padding_mask.is_floating_point()
                and key_padding_mask is not None
                and attention_mask is not None
            ):
                self.VALIDATOR.validate_bias_sum(key_padding_mask, attention_mask)
        if (
            key_padding_mask is attention_inputs.key_padding_mask
            and attention_mask is attention_inputs.attention_mask
        ):
            return attention_inputs
        return replace(
            attention_inputs,
            key_padding_mask=key_padding_mask,
            attention_mask=attention_mask,
        )

    def prepare_masks(
        self, attention_inputs: MultiHeadAttentionInputs
    ) -> tuple[MultiHeadAttentionInputs, Tensor | None]:
        if self.grouped_memory_mask is None:
            return self.prepare_attention_masks(attention_inputs), None
        token_mask, memory_mask = self.grouped_memory_mask.split_attention_mask(
            attention_inputs
        )
        if memory_mask is None:
            return self.prepare_attention_masks(attention_inputs), None
        prepared_tokens = self.prepare_attention_masks(
            replace(attention_inputs, attention_mask=token_mask)
        )
        memory_layout = replace(
            cast(AttentionRuntimeLayout, attention_inputs.runtime_layout),
            source_sequence_length=memory_mask.size(-1),
        )
        self._validate_mask_shapes(None, memory_mask, memory_layout)
        prepared_memory = self._canonical_mask(
            memory_mask, "attention_mask", attention_inputs.query
        )
        self.VALIDATOR.validate_finite_bias(prepared_memory)
        return prepared_tokens, prepared_memory

    def extend_source_memory_masks(
        self,
        attention_inputs: MultiHeadAttentionInputs,
        memory_mask: Tensor | None = None,
    ) -> MultiHeadAttentionInputs:
        if self.grouped_memory_mask is None:
            return attention_inputs
        return self.grouped_memory_mask.extend_masks(attention_inputs, memory_mask)

    def __resolve_causal_attention_mask(
        self,
        attention_mask: Tensor | None,
        runtime_layout: AttentionRuntimeLayout,
        query: Tensor,
    ) -> Tensor | None:
        if not self.causal_attention_mask_flag:
            return attention_mask
        shape = (
            runtime_layout.target_sequence_length,
            runtime_layout.source_sequence_length,
        )
        causal_mask = query.new_full(shape, -torch.inf).triu_(
            diagonal=1 + self.query_offset
        )
        if attention_mask is None:
            return causal_mask
        return attention_mask.masked_fill(causal_mask.isneginf(), -torch.inf)

    def _validate_mask_shapes(
        self,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        runtime_layout: AttentionRuntimeLayout,
    ) -> None:
        self.VALIDATOR.validate_runtime_mask_shapes(
            key_padding_mask, attention_mask, runtime_layout, self.num_heads
        )

    def _canonical_mask(
        self,
        mask: Tensor | None,
        mask_name: str,
        query: Tensor,
    ) -> Tensor | None:
        if mask is None:
            return None
        self.VALIDATOR.validate_mask_is_float_or_bool(mask, mask_name)
        if torch.is_floating_point(mask):
            if not (
                self.source_memory_flag
                or self.cfg.add_key_value_bias_flag
                or self.cfg.zero_attention_flag
                or mask.is_meta
            ):
                # A row constant is irrelevant to normalized scores, but adding it
                # first can erase their differences even without dtype overflow.
                peak = mask.detach().amax(dim=-1, keepdim=True)
                uniform = (
                    peak.isfinite()
                    & (peak != 0)
                    & ((mask == peak) | mask.isneginf()).all(-1, keepdim=True)
                )
                if mask.device.type != "cpu" or uniform.any():
                    mask = mask - peak.masked_fill(~uniform, 0)
            self.VALIDATOR.validate_bias_conversion(mask, query.dtype)
            return mask.to(dtype=query.dtype, device=query.device)
        boolean_mask = mask.to(device=query.device)
        placeholder = torch.zeros_like(boolean_mask, dtype=query.dtype)
        return placeholder.masked_fill_(boolean_mask, -torch.inf)

    def merge_padding_and_attention_mask(
        self,
        attention_inputs: MultiHeadAttentionInputs,
    ) -> MultiHeadAttentionInputs:
        runtime_layout = attention_inputs.runtime_layout
        self.VALIDATOR.validate_attention_mask_merging_runtime_layout(runtime_layout)
        runtime_layout = cast(AttentionRuntimeLayout, runtime_layout)
        key_padding_mask = self.__expand_key_padding_mask_across_heads(
            attention_inputs.key,
            attention_inputs.key_padding_mask,
            runtime_layout,
        )
        merged_attention_mask = self.__combine_padding_and_attention_masks(
            key_padding_mask,
            attention_inputs.attention_mask,
        )
        return replace(
            attention_inputs,
            merged_attention_mask=merged_attention_mask,
        )

    def __expand_key_padding_mask_across_heads(
        self,
        key: Tensor,
        key_padding_mask: Tensor | None,
        runtime_layout: AttentionRuntimeLayout,
    ) -> Tensor | None:
        if key_padding_mask is None:
            return None
        batch_size = runtime_layout.batch_size
        source_sequence_length = key.size(1)
        repeated_key_padding_mask = key_padding_mask.repeat_interleave(
            self.num_heads, dim=0
        )
        branch_count = batch_size * self.num_heads
        expanded_mask_shape = (branch_count, 1, source_sequence_length)
        return repeated_key_padding_mask.reshape(expanded_mask_shape)

    @staticmethod
    def __combine_padding_and_attention_masks(
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
    ) -> Tensor | None:
        if key_padding_mask is None:
            return attention_mask
        if attention_mask is None:
            return key_padding_mask
        return attention_mask + key_padding_mask


class KeyPaddingMask(Mask):
    """Padding-only paths implement causality in their scan, never with a pair matrix."""

    def prepare_attention_masks(
        self, attention_inputs: MultiHeadAttentionInputs
    ) -> MultiHeadAttentionInputs:
        layout = attention_inputs.runtime_layout
        self.VALIDATOR.validate_attention_mask_preparation_runtime_layout(layout)
        assert layout is not None
        padding = attention_inputs.key_padding_mask
        self._validate_mask_shapes(padding, attention_inputs.attention_mask, layout)
        if padding is None:
            return attention_inputs
        canonical = self._canonical_mask(
            padding, "key_padding_mask", attention_inputs.query
        )
        return replace(attention_inputs, key_padding_mask=canonical)
