from torch import Tensor

from emperor.attention._monitoring.diagnostics import ExactAttentionMonitorAdapter


class MixtureAttentionMonitorAdapter(ExactAttentionMonitorAdapter):
    @staticmethod
    def canonicalize(attention_weights: Tensor, num_heads: int) -> Tensor | None:
        if attention_weights.dim() != 5:
            return ExactAttentionMonitorAdapter.canonicalize(
                attention_weights, num_heads
            )
        if num_heads <= 0 or attention_weights.size(2) != num_heads:
            return None
        return attention_weights.detach().float().flatten(0, 1)
