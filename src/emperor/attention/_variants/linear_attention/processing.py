from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from emperor.attention._ops.processing import ProcessorBase
from emperor.attention._variants.linear_attention.feature_map import EluFeatureMap

if TYPE_CHECKING:
    from emperor.attention._config import LinearAttentionConfig
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import MultiHeadAttentionInputs


class _CausalProduct(torch.autograd.Function):
    """Inclusive prefix numerator with recomputation instead of saved matrix histories."""

    if TYPE_CHECKING:

        @classmethod
        def apply(cls, *args: Any, **kwargs: Any) -> Tensor: ...

    @staticmethod
    def forward(
        ctx: Any, query: Tensor, key: Tensor, value: Tensor, chunk_size: int
    ) -> Tensor:
        # Treat chunk_size as a ceiling. Even a short sequence need not
        # allocate a full history of outer-product matrices in one tile.
        if chunk_size >= key.size(1):
            chunk_size = (key.size(1) + 1) // 2
        ctx.save_for_backward(query, key, value)
        ctx.chunk_size = chunk_size
        return _CausalProduct.__read_prefixes(query, key, value, chunk_size)

    @staticmethod
    def __accumulate_tile(left: Tensor, right: Tensor, carry: Tensor) -> Tensor:
        updates = left.unsqueeze(-1) * right.unsqueeze(-2)
        return updates.cumsum(dim=1).add_(carry)

    @staticmethod
    def __read_prefixes(
        query: Tensor, key: Tensor, value: Tensor, chunk_size: int
    ) -> Tensor:
        carry = key.new_zeros(key.size(0), 1, key.size(-1), value.size(-1))
        reads: list[Tensor] = []
        for start in range(0, key.size(1), chunk_size):
            section = slice(start, start + chunk_size)
            states = _CausalProduct.__accumulate_tile(
                key[:, section], value[:, section], carry
            )
            reads.append((query[:, section].unsqueeze(-2) @ states).squeeze(-2))
            # A view would retain the whole tile during the next allocation.
            carry = states[:, -1:].clone()
            del states
        return torch.cat(reads, dim=1)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, None]:
        (upstream,) = grad_outputs
        # Eqs. 13–15 of Transformers are RNNs. Each key or value contributes
        # to its own read and every later read, so both adjoints use suffixes.
        query, key, value = ctx.saved_tensors
        grad_query = _CausalProduct.__read_prefixes(
            upstream, value, key, ctx.chunk_size
        )
        suffix = key.new_zeros(key.size(0), 1, key.size(-1), value.size(-1))
        grad_keys: list[Tensor] = []
        grad_values: list[Tensor] = []
        for end in range(key.size(1), 0, -ctx.chunk_size):
            section = slice(max(0, end - ctx.chunk_size), end)
            # Reverse the vectors, avoiding reversal of a tile of outer products.
            states = _CausalProduct.__accumulate_tile(
                query[:, section].flip(1), upstream[:, section].flip(1), suffix
            )
            grad_keys.append(
                (states @ value[:, section].flip(1).unsqueeze(-1)).squeeze(-1)
            )
            grad_values.append(
                (key[:, section].flip(1).unsqueeze(-2) @ states).squeeze(-2)
            )
            suffix = states[:, -1:].clone()
            del states
        grad_key = torch.cat(grad_keys, dim=1).flip(1)
        grad_value = torch.cat(grad_values, dim=1).flip(1)
        return grad_query, grad_key, grad_value, None


class LinearAttentionProcessor(ProcessorBase):
    def __init__(
        self,
        cfg: "LinearAttentionConfig",
        projector: "ProjectorBase",
        reshaper: "ReshaperBase",
    ) -> None:
        super().__init__(cfg, projector, reshaper)
        self.feature_map = self._build_feature_map(cfg)
        self.causal = bool(cfg.causal_attention_mask_flag)
        self.epsilon = 1e-6 if cfg.epsilon is None else float(cfg.epsilon)
        # A representable offset can still leave the mass product or the
        # derivative of the quotient outside the accumulator's range. Keep
        # extra precision for such offsets, even after casts or under AMP.
        single = torch.finfo(torch.float32)
        self._epsilon_needs_double = not single.tiny**0.5 <= self.epsilon <= single.max
        # At the FP64 floor there is no wider accumulator. Rescale small
        # queries so a pair of features near sqrt(epsilon) stays representable.
        self._query_scale_floor = (
            self.epsilon**0.5
            if self.epsilon < torch.finfo(torch.float64).tiny ** 0.5
            else 1.0
        )
        self.chunk_size = 64 if cfg.chunk_size is None else cfg.chunk_size

    def _build_feature_map(self, cfg: "LinearAttentionConfig") -> nn.Module:
        return EluFeatureMap()

    def compute_attention(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> tuple[Tensor, None]:
        dtype = attention_inputs.value.dtype
        use_double = dtype == torch.float64 or self._epsilon_needs_double
        accumulation_dtype = torch.float64 if use_double else torch.float32
        with self._accumulation_context(attention_inputs.value):
            query = self.feature_map(attention_inputs.query.to(accumulation_dtype))
            key = self.feature_map(attention_inputs.key.to(accumulation_dtype))
            value = attention_inputs.value.to(accumulation_dtype)
            if attention_inputs.merged_attention_mask is not None:
                # The feature of an input zero is one. Mask the mapped keys.
                excluded = attention_inputs.merged_attention_mask.transpose(
                    1, 2
                ).isneginf()
                key = key.masked_fill(excluded, 0)
                value = value.masked_fill(excluded, 0)
            weighted = self.__read_summary(query, key, value)
        return self._compute_head_output(weighted.to(dtype), attention_inputs), None

    def __read_summary(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        # Scale the entire ratio, including epsilon, to avoid an overflowing
        # numerator when a large query reads a large but finite KV summary.
        scale = (
            query.detach().amax(dim=-1, keepdim=True).clamp_min(self._query_scale_floor)
        )
        query = query / scale
        if self.causal:
            numerator = _CausalProduct.apply(query, key, value, self.chunk_size)
            mass = (query * key.cumsum(dim=1)).sum(dim=-1, keepdim=True)
        else:
            summary = key.transpose(1, 2) @ value
            numerator = query @ summary
            mass = query @ key.sum(dim=1).unsqueeze(-1)
        empty = mass == 0
        denominator = (mass + self.epsilon / scale).masked_fill(empty, 1)
        return numerator.masked_fill(empty, 0) / denominator
