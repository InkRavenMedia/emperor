import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.attention._ops.processing import ProcessorBase

if TYPE_CHECKING:
    from emperor.attention._config import DifferentialAttentionConfig
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import MultiHeadAttentionInputs


class DifferentialAttentionProcessor(ProcessorBase):
    """Subtract the two reads before head normalization, as in Differential Transformer §2.1."""

    def __init__(
        self,
        cfg: "DifferentialAttentionConfig",
        projector: "ProjectorBase",
        reshaper: "ReshaperBase",
    ) -> None:
        super().__init__(cfg, projector, reshaper)
        depth = cfg.layer_index if cfg.layer_index is not None else 0
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)
        # One vector pair per stream, shared across every head in this layer.
        stream_width = self.qk_head_dim // 2
        self.lambda_query = nn.Parameter(torch.empty(2, stream_width).normal_(std=0.1))
        self.lambda_key = nn.Parameter(torch.empty(2, stream_width).normal_(std=0.1))
        epsilon = cfg.rms_epsilon if cfg.rms_epsilon is not None else 1e-5
        # Apply the learned scale after normalizing in accumulation precision.
        self.head_norm = nn.RMSNorm(
            self.v_head_dim, eps=epsilon, elementwise_affine=False
        )
        self.head_scale = nn.Parameter(torch.ones(self.v_head_dim))

    def compute_attention(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> tuple[Tensor, None]:
        inputs = attention_inputs
        value = inputs.value
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        with self._accumulation_context(value):
            signed_read = self.__compute_signed_read(inputs, dtype)
            scale = self.head_scale.to(dtype) * (1 - self.lambda_init)
            normalized = self.head_norm(signed_read) * scale
        return self._compute_head_output(normalized.to(value.dtype), inputs), None

    def __compute_signed_read(
        self, inputs: "MultiHeadAttentionInputs", dtype: torch.dtype
    ) -> Tensor:
        # Treat batch * heads as independent heads of one SDPA batch. The merged
        # [target, source] or [batch * heads, target, source] mask broadcasts directly.
        query_first, query_second = inputs.query.to(dtype).unsqueeze(0).chunk(2, dim=-1)
        key_first, key_second = inputs.key.to(dtype).unsqueeze(0).chunk(2, dim=-1)
        values = inputs.value.to(dtype).unsqueeze(0)
        mask = inputs.merged_attention_mask
        if mask is not None:
            mask = mask.to(dtype)
        first = F.scaled_dot_product_attention(query_first, key_first, values, mask)
        second = F.scaled_dot_product_attention(query_second, key_second, values, mask)
        return (first - self.__coefficient(dtype) * second).squeeze(0)

    def __coefficient(self, dtype: torch.dtype) -> Tensor:
        products = (self.lambda_query.to(dtype) * self.lambda_key.to(dtype)).sum(dim=-1)
        # Leave headroom for squaring the read in RMSNorm. Shift both extremes by
        # the same amount to preserve their order and relative exponential weights.
        limit = math.log(torch.finfo(dtype).max) / 4
        bounded = torch.minimum(products, products - products.amax() + limit)
        positive, negative = bounded.exp().unbind()
        return positive - negative + self.lambda_init
