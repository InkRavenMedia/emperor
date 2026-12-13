"""Private mixture-of-attention-heads bias implementation."""

from typing import TYPE_CHECKING

from torch import Tensor

from emperor.attention._ops.bias import KeyValueBias
from emperor.attention._variants.mixture.validation import (
    MixtureOfAttentionHeadsValidator,
)

if TYPE_CHECKING:
    from emperor.attention._runtime import AttentionRuntimeLayout
    from emperor.attention._variants.mixture.config import (
        MixtureAttentionConfig,
    )


class MixtureOfAttentionHeadsKeyValueBias(KeyValueBias):
    VALIDATOR = MixtureOfAttentionHeadsValidator

    def __init__(self, cfg: "MixtureAttentionConfig") -> None:
        super().__init__(cfg)
        self.kv_has_expert_axis: bool = cfg.kv_has_expert_axis
        self.expert_branch_count: int = cfg.expert_branch_count

    def _expand_bias_vector(
        self,
        bias_vector: Tensor,
        projection: Tensor,
        runtime_layout: "AttentionRuntimeLayout | None" = None,
    ) -> Tensor:
        if not self.kv_has_expert_axis:
            return super()._expand_bias_vector(
                bias_vector,
                projection,
                runtime_layout,
            )

        batch_size = (
            runtime_layout.batch_size if runtime_layout is not None else self.batch_size
        )
        branch_count = projection.size(0)
        expected_branch_count = batch_size * self.expert_branch_count * self.num_heads
        self.VALIDATOR.validate_expert_projection_branch_count(
            branch_count,
            expected_branch_count,
        )
        head_dim = projection.size(-1)
        bias_by_head = bias_vector.reshape(self.num_heads, head_dim)
        expanded_bias = bias_by_head.repeat(batch_size * self.expert_branch_count, 1)
        return expanded_bias.reshape(branch_count, 1, head_dim)
