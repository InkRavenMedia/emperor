"""Private attention reshaping operations."""

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.attention._shapes import AttentionValidatorBase

if TYPE_CHECKING:
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )


class ReshaperBase:
    VALIDATOR = AttentionValidatorBase

    def __init__(self, cfg: "MultiHeadAttentionConfig") -> None:
        self.cfg = cfg
        self.batch_size = cast(int, cfg.batch_size)
        self.num_heads = cast(int, cfg.num_heads)
        self.embedding_dim = cast(int, cfg.embedding_dim)
        self.target_sequence_length = cast(int, cfg.target_sequence_length)
        self.query_key_projection_dim = cast(int, cfg.query_key_projection_dim)
        self.value_projection_dim = cast(int, cfg.value_projection_dim)
        self.head_dim = self.embedding_dim // self.num_heads
        self.qk_head_dim, self.v_head_dim = self.__resolve_qkv_head_dim()

    def __resolve_qkv_head_dim(self) -> tuple[int, int]:
        query_width = self.query_key_projection_dim or self.embedding_dim
        value_width = self.value_projection_dim or self.embedding_dim
        return query_width // self.num_heads, value_width // self.num_heads

    def reshape_qkv_for_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        raise NotImplementedError(
            "reshape_qkv_for_attention must be implemented by subclass."
        )

    def reshape_before_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        return attention_inputs

    def _reshape_query(
        self, query: Tensor, runtime_layout: "AttentionRuntimeLayout | None" = None
    ) -> Tensor:
        is_runtime_layout_available = runtime_layout is not None
        batch_size = (
            runtime_layout.batch_size
            if is_runtime_layout_available
            else self.batch_size
        )
        target_sequence_length = (
            runtime_layout.target_sequence_length
            if is_runtime_layout_available
            else self.target_sequence_length
        )
        q_shape = (
            batch_size,
            self.num_heads,
            target_sequence_length,
            self.qk_head_dim,
        )
        return query.view(q_shape)

    def _reshape_kv(
        self,
        key: Tensor,
        value: Tensor,
        runtime_layout: "AttentionRuntimeLayout | None" = None,
    ) -> tuple[Tensor, Tensor]:
        batch_size = (
            runtime_layout.batch_size if runtime_layout is not None else self.batch_size
        )
        head_layout = (batch_size, self.num_heads, -1)
        return key.view(*head_layout, self.qk_head_dim), value.view(
            *head_layout, self.v_head_dim
        )


class AttentionReshaper(ReshaperBase):
    def reshape_qkv_for_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        static_keys = attention_inputs.static_key
        static_values = attention_inputs.static_value
        runtime_layout = attention_inputs.runtime_layout
        self.VALIDATOR.validate_static_projection_shapes(
            self, static_keys, static_values, runtime_layout
        )

        batch_size = (
            runtime_layout.batch_size if runtime_layout is not None else self.batch_size
        )
        query_branches, source_branches = self._projection_branch_counts(batch_size)
        query = self.__split_heads(
            attention_inputs.query, query_branches, self.qk_head_dim
        )
        key = static_keys
        if key is None:
            key = self.__split_heads(
                attention_inputs.key, source_branches, self.qk_head_dim
            )
        value = static_values
        if value is None:
            value = self.__split_heads(
                attention_inputs.value, source_branches, self.v_head_dim
            )

        return replace(attention_inputs, query=query, key=key, value=value)

    def _projection_branch_counts(self, batch_size: int) -> tuple[int, int]:
        branches = batch_size * self.num_heads
        return branches, branches

    @staticmethod
    def __split_heads(projection: Tensor, branches: int, head_dim: int) -> Tensor:
        sequence_length = projection.size(0)
        by_head = projection.reshape(sequence_length, branches, head_dim)
        return by_head.transpose(0, 1)

    def reshape_before_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        runtime_layout = attention_inputs.runtime_layout
        query = self._reshape_query(attention_inputs.query, runtime_layout)
        key, value = self._reshape_kv(
            attention_inputs.key,
            attention_inputs.value,
            runtime_layout,
        )
        return replace(attention_inputs, query=query, key=key, value=value)
