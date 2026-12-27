import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.attention._ops.processing import ProcessorBase

if TYPE_CHECKING:
    from emperor.attention._config import LinformerAttentionConfig
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import MultiHeadAttentionInputs


class LinformerProcessor(ProcessorBase):
    def __init__(
        self,
        cfg: "LinformerAttentionConfig",
        projector: "ProjectorBase",
        reshaper: "ReshaperBase",
    ) -> None:
        super().__init__(cfg, projector, reshaper)
        capacity = cast(int, cfg.source_sequence_length)
        rank = cfg.rank or min(64, capacity)
        shape = (1 if cfg.share_heads_flag else self.num_heads, rank, capacity)
        # Per-matrix Xavier limits exclude the leading head axis.
        limit = math.sqrt(6.0 / (rank + capacity))
        self.key_compression = nn.Parameter(torch.empty(shape).uniform_(-limit, limit))
        self.value_compression = nn.Parameter(
            torch.empty(shape).uniform_(-limit, limit)
        )

    def compute_attention(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> tuple[Tensor, None]:
        value = attention_inputs.value
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        with self._accumulation_context(value):
            query = attention_inputs.query.to(dtype).reshape(
                -1, self.num_heads, attention_inputs.query.size(1), self.qk_head_dim
            )
            key = self.__compress(attention_inputs.key.to(dtype), self.key_compression)
            compact = self.__compress(value.to(dtype), self.value_compression)
            reads = F.scaled_dot_product_attention(
                query,
                key,
                compact,
                dropout_p=self.dropout_probability if self.training else 0.0,
            )
        # The softmax indexes learned slots. It cannot represent input token probabilities.
        return self._compute_head_output(
            reads.flatten(0, 1).to(value.dtype), attention_inputs
        ), None

    def __compress(self, features: Tensor, matrix: Tensor) -> Tensor:
        # ProjectorBase has already zeroed excluded rows after the affine or nonlinear model.
        sequence = features.reshape(
            -1, self.num_heads, features.size(1), features.size(2)
        )
        projection = matrix[..., : features.size(1)].to(features.dtype)
        return torch.einsum("hrs,bhsd->bhrd", projection, sequence)
