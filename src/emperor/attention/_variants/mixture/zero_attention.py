"""Private mixture-of-attention-heads zero-attention implementation."""

from typing import TYPE_CHECKING

from emperor.attention._ops.zero_attention import ZeroAttention

if TYPE_CHECKING:
    from emperor.attention._runtime import AttentionRuntimeLayout
    from emperor.attention._variants.mixture.config import (
        MixtureAttentionConfig,
    )


class MixtureOfAttentionHeadsZeroAttention(ZeroAttention):
    def __init__(self, cfg: "MixtureAttentionConfig") -> None:
        super().__init__(cfg)
        self.kv_has_expert_axis: bool = cfg.kv_has_expert_axis
        self.expert_branch_count: int = cfg.expert_branch_count

    def _get_branch_count(
        self, runtime_layout: "AttentionRuntimeLayout | None" = None
    ) -> int:
        if not self.kv_has_expert_axis:
            return super()._get_branch_count(runtime_layout)

        batch_size = (
            runtime_layout.batch_size if runtime_layout is not None else self.batch_size
        )
        return batch_size * self.expert_branch_count * self.num_heads
