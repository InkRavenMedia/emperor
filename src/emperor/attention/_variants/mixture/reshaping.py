"""Private mixture-of-attention-heads reshaping implementation."""

from typing import TYPE_CHECKING

from torch import Tensor

from emperor.attention._ops.reshaping import AttentionReshaper

if TYPE_CHECKING:
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )
    from emperor.attention._variants.mixture.config import (
        MixtureAttentionConfig,
    )


class MixtureOfAttentionHeadsReshaper(AttentionReshaper):
    def __init__(self, cfg: "MixtureAttentionConfig") -> None:
        super().__init__(cfg)
        self.expert_branch_count: int = cfg.expert_branch_count
        self.kv_has_expert_axis: bool = cfg.kv_has_expert_axis

    def reshape_qkv_for_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        if self.kv_has_expert_axis and (
            attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ):
            raise ValueError(
                "static key/value projections are not supported when "
                "use_kv_expert_models_flag is True."
            )
        return super().reshape_qkv_for_attention(attention_inputs)

    def _projection_branch_counts(self, batch_size: int) -> tuple[int, int]:
        shared_branches = batch_size * self.num_heads
        query_branches = shared_branches * self.expert_branch_count
        source_branches = query_branches if self.kv_has_expert_axis else shared_branches
        return query_branches, source_branches

    def _reshape_query(
        self, query: Tensor, runtime_layout: "AttentionRuntimeLayout | None" = None
    ) -> Tensor:
        batch_size = (
            runtime_layout.batch_size if runtime_layout is not None else self.batch_size
        )
        q_shape = (
            batch_size,
            self.expert_branch_count,
            self.num_heads,
            -1,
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
        if not self.kv_has_expert_axis:
            return super()._reshape_kv(key, value, runtime_layout)
        head_layout = (batch_size, self.expert_branch_count, self.num_heads, -1)
        return key.view(*head_layout, self.qk_head_dim), value.view(
            *head_layout, self.v_head_dim
        )
