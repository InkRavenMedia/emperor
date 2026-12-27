from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from emperor.attention._runtime import MultiHeadAttentionInputs

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from torch import Tensor
    from torch.nn import Module

    vector_norm: Callable[[Tensor], Tensor]
else:
    from torch.linalg import vector_norm


@dataclass
class AttentionObservation:
    projected_inputs: MultiHeadAttentionInputs | None = None
    processor_inputs: MultiHeadAttentionInputs | None = None
    raw_attention_logits: Tensor | None = None
    normalized_attention_weights: Tensor | None = None
    exact_attention_weights: Tensor | None = None
    restored_output: Tensor | None = None
    auxiliary_loss: Tensor | None = None
    key_padding_mask: Tensor | None = None


@dataclass(frozen=True)
class AttentionDiagnosticMetrics:
    query_norm_mean: Tensor | None
    key_norm_mean: Tensor | None
    value_norm_mean: Tensor | None
    output_norm: Tensor | None
    auxiliary_loss: Tensor | None
    configured_dropout_probability: Tensor
    mask_coverage: Tensor
    per_head_entropy: Tensor | None
    per_head_max_probability: Tensor | None
    weight_source: Literal["exact", "approximate"] | None
    dropout_zero_fraction: Tensor | None
    finite_raw_attention_logit_mean: Tensor | None = None
    finite_raw_attention_logit_std: Tensor | None = None
    pre_dropout_per_head_entropy: Tensor | None = None
    pre_dropout_per_head_max_probability: Tensor | None = None
    token_padding_fraction: Tensor | None = None
    weight_zero_fraction: Tensor | None = None


class AttentionMonitorAdapter:
    def __init__(
        self,
        *,
        allow_approximation: bool = True,
        projection_roles: tuple[str, ...] = ("query", "key", "value"),
    ) -> None:
        self.projection_roles = projection_roles
        self.allow_approximation = allow_approximation

    @staticmethod
    def for_module(
        attention_module: Module,
    ) -> AttentionMonitorAdapter:
        from emperor.attention._ops.processing import (
            MaskedAttentionProcessor,
            ProcessorBase,
        )
        from emperor.attention._variants.independent.processing import (
            IndependentProcessor,
        )
        from emperor.attention._variants.mixture.processing import (
            MixtureOfAttentionHeadsProcessor,
        )

        processor = getattr(attention_module, "processor", None)
        if isinstance(processor, MixtureOfAttentionHeadsProcessor):
            from emperor.attention._variants.mixture.monitoring import (
                MixtureAttentionMonitorAdapter,
            )

            return MixtureAttentionMonitorAdapter()
        if isinstance(processor, MaskedAttentionProcessor):
            roles = processor.projection_roles
            if roles != _EXACT_ATTENTION_MONITOR_ADAPTER.projection_roles:
                return ExactAttentionMonitorAdapter(
                    allow_approximation=False, projection_roles=roles
                )
            return _EXACT_ATTENTION_MONITOR_ADAPTER
        if isinstance(processor, ProcessorBase) and not isinstance(
            processor, IndependentProcessor
        ):
            # Kernel, signed and stateful methods have no softmax QK probability map.
            return AttentionMonitorAdapter(allow_approximation=False)
        return _DEFAULT_ATTENTION_MONITOR_ADAPTER

    @property
    def raw_attention_logit_method_name(self) -> str | None:
        return None

    @property
    def normalized_attention_weight_method_name(self) -> str | None:
        return None

    @property
    def exact_weight_method_name(self) -> str | None:
        return None

    @staticmethod
    def canonicalize(attention_weights: Tensor, num_heads: int) -> Tensor | None:
        if num_heads <= 0:
            return None
        detached_weights = attention_weights.detach().float()
        if detached_weights.dim() == 4:
            if detached_weights.size(1) == num_heads:
                return detached_weights
            if detached_weights.size(0) == num_heads:
                return detached_weights.permute(1, 0, 2, 3)
        if detached_weights.dim() == 3 and detached_weights.size(0) % num_heads == 0:
            return detached_weights.reshape(
                -1,
                num_heads,
                detached_weights.size(-2),
                detached_weights.size(-1),
            )
        return None


class ExactAttentionMonitorAdapter(AttentionMonitorAdapter):
    @property
    def raw_attention_logit_method_name(self) -> str:
        return "_compute_raw_masked_attention_logits"

    @property
    def normalized_attention_weight_method_name(self) -> str:
        return "_compute_normalized_attention_weights"

    @property
    def exact_weight_method_name(self) -> str:
        return "_compute_masked_attention_weights"


_DEFAULT_ATTENTION_MONITOR_ADAPTER = AttentionMonitorAdapter()
_EXACT_ATTENTION_MONITOR_ADAPTER = ExactAttentionMonitorAdapter()


class AttentionDiagnostics:
    DEAD_HEAD_ENTROPY_FLOOR = 1e-6

    def __init__(
        self,
        monitor_adapter: AttentionMonitorAdapter | None = None,
    ) -> None:
        self._monitor_adapter = monitor_adapter or _DEFAULT_ATTENTION_MONITOR_ADAPTER

    def calculate(
        self,
        observation: AttentionObservation,
        *,
        num_heads: int,
        configured_dropout_probability: float,
        monitor_adapter: AttentionMonitorAdapter | None = None,
    ) -> AttentionDiagnosticMetrics:
        roles = (monitor_adapter or self._monitor_adapter).projection_roles
        projected_inputs = observation.projected_inputs
        processor_inputs = observation.processor_inputs
        exact_weights = observation.exact_attention_weights
        selected_weights = exact_weights
        weight_source: Literal["exact", "approximate"] | None = None
        if exact_weights is not None:
            weight_source = "exact"
        elif (monitor_adapter or self._monitor_adapter).allow_approximation:
            selected_weights = self.approximate_attention_weights(
                processor_inputs,
            )
            if selected_weights is not None:
                weight_source = "approximate"
        per_head_entropy, per_head_max_probability = self.per_head_statistics(
            selected_weights,
            num_heads,
            monitor_adapter,
        )
        normalized = observation.normalized_attention_weights
        # Detach creates different Tensor objects even when dropout and the
        # final dtype conversion both leave the same strided view intact.
        if (
            normalized is not None
            and exact_weights is not None
            and normalized.dtype == exact_weights.dtype
            and normalized.is_set_to(exact_weights)
        ):
            pre_dropout_entropy = per_head_entropy
            pre_dropout_max_probability = per_head_max_probability
        else:
            pre_dropout_entropy, pre_dropout_max_probability = self.per_head_statistics(
                normalized, num_heads, monitor_adapter
            )
        raw_logit_mean, raw_logit_std = self.finite_tensor_statistics(
            observation.raw_attention_logits
        )
        token_padding = self.__token_padding_fraction(observation.key_padding_mask)
        # Processors expose a merged pair mask, including finite additive biases.
        # Token mixers only mask whole tokens and never construct a pair mask.
        if processor_inputs is not None:
            mask_coverage = self.mask_coverage(processor_inputs.merged_attention_mask)
        elif token_padding is not None:
            mask_coverage = token_padding
        else:
            mask_coverage = torch.zeros(())
        weight_zeros, dropout_zeros = self.__zero_fractions(
            normalized,
            exact_weights,
            configured_dropout_probability,
        )
        return AttentionDiagnosticMetrics(
            query_norm_mean=self.__projection_norm(projected_inputs, "query")
            if "query" in roles
            else None,
            key_norm_mean=self.__projection_norm(projected_inputs, "key")
            if "key" in roles
            else None,
            value_norm_mean=self.__projection_norm(projected_inputs, "value"),
            output_norm=self.__output_norm(observation.restored_output),
            auxiliary_loss=self.__mean(observation.auxiliary_loss),
            configured_dropout_probability=torch.tensor(
                float(configured_dropout_probability)
            ),
            mask_coverage=mask_coverage,
            token_padding_fraction=token_padding,
            per_head_entropy=per_head_entropy,
            per_head_max_probability=per_head_max_probability,
            weight_source=weight_source,
            dropout_zero_fraction=dropout_zeros,
            weight_zero_fraction=weight_zeros,
            finite_raw_attention_logit_mean=raw_logit_mean,
            finite_raw_attention_logit_std=raw_logit_std,
            pre_dropout_per_head_entropy=pre_dropout_entropy,
            pre_dropout_per_head_max_probability=pre_dropout_max_probability,
        )

    @staticmethod
    def __token_padding_fraction(mask: Tensor | None) -> Tensor | None:
        if mask is None or mask.numel() == 0:
            return None
        excluded = mask.detach()
        if excluded.dtype != torch.bool:
            excluded = excluded.isneginf()
        return excluded.mean(dtype=torch.float32)

    @staticmethod
    def __zero_fractions(
        normalized: Tensor | None,
        exact: Tensor | None,
        dropout_probability: float,
    ) -> tuple[Tensor | None, Tensor | None]:
        if exact is None or exact.numel() == 0:
            return None, None
        zeros = exact.detach() == 0
        weight_zeros = zeros.mean(dtype=torch.float32)
        # Returned weights alone also reveal support when dropout is disabled.
        if normalized is None and dropout_probability == 0:
            normalized = exact
        if normalized is None or normalized.shape != exact.shape:
            return weight_zeros, None
        # A probability that rounds to zero in the returned dtype is not observed dropout.
        eligible = normalized.detach().to(exact.dtype) > 0
        count = eligible.sum()
        if not count:
            return weight_zeros, None
        return weight_zeros, (eligible & zeros).sum(dtype=torch.float32) / count

    @staticmethod
    def finite_tensor_statistics(
        values: Tensor | None,
    ) -> tuple[Tensor | None, Tensor | None]:
        if values is None or values.numel() == 0:
            return None, None
        detached_values = values.detach().float()
        finite_values = detached_values[torch.isfinite(detached_values)]
        if finite_values.numel() == 0:
            return None, None
        return finite_values.mean(), finite_values.std(unbiased=False)

    @staticmethod
    def approximate_attention_weights(
        processor_inputs: MultiHeadAttentionInputs | None,
    ) -> Tensor | None:
        if processor_inputs is None:
            return None
        query = processor_inputs.query
        key = processor_inputs.key
        if query.dim() not in (3, 4) or key.dim() not in (3, 4):
            return None
        query_values = query.detach().float()
        key_values = key.detach().float()
        attention_scores = torch.matmul(
            query_values * query_values.size(-1) ** -0.5,
            key_values.transpose(-2, -1),
        )
        if processor_inputs.merged_attention_mask is not None:
            detached_mask = processor_inputs.merged_attention_mask.detach()
            try:
                if detached_mask.dtype == torch.bool:
                    attention_scores = attention_scores.masked_fill(
                        detached_mask,
                        -torch.inf,
                    )
                else:
                    attention_scores = attention_scores + detached_mask.float()
            except RuntimeError:
                return None
        fully_masked_rows = torch.isneginf(attention_scores).all(
            dim=-1,
            keepdim=True,
        )
        safe_attention_scores = attention_scores.masked_fill(
            fully_masked_rows,
            0.0,
        )
        weights = F.softmax(safe_attention_scores, dim=-1)
        return weights.masked_fill(fully_masked_rows, 0.0)

    def per_head_statistics(
        self,
        attention_weights: Tensor | None,
        num_heads: int,
        monitor_adapter: AttentionMonitorAdapter | None = None,
    ) -> tuple[Tensor | None, Tensor | None]:
        if attention_weights is None:
            return None, None
        adapter = monitor_adapter or self._monitor_adapter
        weights_by_head = adapter.canonicalize(
            attention_weights,
            num_heads,
        )
        if weights_by_head is None or weights_by_head.numel() == 0:
            return None, None
        normalized_weights = weights_by_head / weights_by_head.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-12)
        target_entropy = -(
            normalized_weights.clamp_min(1e-12).log() * normalized_weights
        ).sum(dim=-1)
        target_max_probability = normalized_weights.max(dim=-1).values
        aggregate_dimensions = tuple(
            dimension for dimension in range(target_entropy.dim()) if dimension != 1
        )
        return (
            target_entropy.mean(dim=aggregate_dimensions),
            target_max_probability.mean(dim=aggregate_dimensions),
        )

    @staticmethod
    def mask_coverage(attention_mask: Tensor | None) -> Tensor:
        if attention_mask is None or attention_mask.numel() == 0:
            return torch.zeros(())
        detached_mask = attention_mask.detach().float()
        if attention_mask.dtype == torch.bool:
            return detached_mask.mean()
        return (detached_mask != 0.0).float().mean()

    @staticmethod
    def __projection_norm(
        projected_inputs: MultiHeadAttentionInputs | None,
        name: str,
    ) -> Tensor | None:
        if projected_inputs is None:
            return None
        projection = getattr(projected_inputs, name).detach().float()
        return projection.norm(dim=-1).mean()

    @staticmethod
    def __output_norm(restored_output: Tensor | None) -> Tensor | None:
        return (
            vector_norm(restored_output.detach().float())
            if restored_output is not None
            else None
        )

    @staticmethod
    def __mean(value: Tensor | None) -> Tensor | None:
        return value.detach().float().mean() if value is not None else None
