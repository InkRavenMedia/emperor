from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .metrics import _MonitorMetric

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


@dataclass(frozen=True)
class _BankDistributionSummary:
    per_slot_utilization: Tensor
    mean_per_sample_entropy: Tensor

    @classmethod
    def from_logits(
        cls,
        bank_module: Module,
        bank_logits: Tensor,
    ) -> _BankDistributionSummary | None:
        from emperor.augmentations.adaptive_parameters._biases.variants.weighted_bank import (
            WeightedBankDynamicBias,
        )

        from .._biases.variants.matrix_mixture import MatrixBiasMixture
        from .._weights.variants.layered_weighted_bank import (
            LayeredWeightedBankDynamicWeight,
        )
        from .._weights.variants.matrix_mixture import MatrixWeightsMixture
        from .._weights.variants.soft_weighted_bank import (
            SoftWeightedBankDynamicWeight,
        )

        if isinstance(bank_module, (MatrixWeightsMixture, MatrixBiasMixture)):
            dispatch_weights = bank_module.routing.compute_dispatch_weights(
                bank_logits.unsqueeze(-1)
            ).squeeze(-1)
            return cls(
                per_slot_utilization=dispatch_weights.mean(dim=0),
                mean_per_sample_entropy=cls.entropy(dispatch_weights).mean(),
            )
        if isinstance(bank_module, SoftWeightedBankDynamicWeight):
            return cls.__soft_weighted_bank(bank_module, bank_logits)
        if isinstance(bank_module, LayeredWeightedBankDynamicWeight):
            return cls.__layered_weighted_bank(bank_module, bank_logits)
        if isinstance(bank_module, WeightedBankDynamicBias):
            return cls.__weighted_bank_bias(bank_module, bank_logits)
        return None

    @staticmethod
    def entropy(distribution: Tensor) -> Tensor:
        safe_distribution = distribution.clamp_min(1e-9)
        return -(safe_distribution.log() * distribution).sum(dim=-1)

    @classmethod
    def __soft_weighted_bank(
        cls,
        bank_module: Module,
        bank_logits: Tensor,
    ) -> _BankDistributionSummary:
        reshaped_logits = bank_logits.view(
            -1,
            bank_module.generator_depth,
            bank_module.input_dim,
            bank_module.expanded_bank_row_count,
        )
        bank_distribution = torch.softmax(reshaped_logits, dim=-1)
        return cls(
            per_slot_utilization=bank_distribution.mean(dim=(0, 1, 2)),
            mean_per_sample_entropy=cls.entropy(bank_distribution).mean(),
        )

    @classmethod
    def __layered_weighted_bank(
        cls,
        bank_module: Module,
        bank_logits: Tensor,
    ) -> _BankDistributionSummary:
        bank_distribution = torch.softmax(bank_logits, dim=-1)
        reshaped_distribution = bank_distribution.view(
            -1,
            bank_module.generator_depth,
            bank_module.input_dim,
            bank_module.bank_expansion_factor,
        )
        return cls(
            per_slot_utilization=reshaped_distribution.sum(dim=2).mean(dim=(0, 1)),
            mean_per_sample_entropy=cls.entropy(bank_distribution).mean(),
        )

    @classmethod
    def __weighted_bank_bias(
        cls,
        bank_module: Module,
        bank_logits: Tensor,
    ) -> _BankDistributionSummary:
        bank_distribution = torch.softmax(bank_logits, dim=-1)
        flat_distribution = bank_distribution.reshape(
            -1,
            bank_module.bank_expansion_factor,
        )
        return cls(
            per_slot_utilization=flat_distribution.mean(dim=0),
            mean_per_sample_entropy=cls.entropy(flat_distribution).mean(),
        )


@dataclass(frozen=True)
class WeightBankDiagnosticFacts:
    scalars: tuple[_MonitorMetric, ...]
    per_slot_utilization: Tensor

    @classmethod
    def collect(
        cls,
        bank_module: Module,
        bank_logits: Tensor,
        *,
        dead_slot_utilization_floor: float,
        include_per_slot_scalars: bool,
    ) -> WeightBankDiagnosticFacts | None:
        distribution_summary = _BankDistributionSummary.from_logits(
            bank_module, bank_logits
        )
        if distribution_summary is None:
            return None

        utilization = distribution_summary.per_slot_utilization.float()
        coefficient_of_variation = utilization.new_zeros(())
        if utilization.numel() > 1:
            coefficient_of_variation = utilization.std() / utilization.mean().clamp_min(
                1e-6
            )

        scalar_metrics = [
            _MonitorMetric(
                "selection_entropy_marginal",
                _BankDistributionSummary.entropy(utilization),
            ),
            _MonitorMetric(
                "selection_entropy_mean",
                distribution_summary.mean_per_sample_entropy,
            ),
            _MonitorMetric(
                "utilization_coefficient_of_variation",
                coefficient_of_variation,
            ),
            _MonitorMetric(
                "active_slots",
                (utilization > dead_slot_utilization_floor).sum().float(),
            ),
            _MonitorMetric(
                "dead_slot_fraction",
                (utilization <= dead_slot_utilization_floor).float().mean(),
            ),
            _MonitorMetric("max_utilization", utilization.max()),
            _MonitorMetric("min_utilization", utilization.min()),
        ]
        if include_per_slot_scalars:
            scalar_metrics.extend(
                _MonitorMetric(f"slot_{slot_index}/utilization", slot_utilization)
                for slot_index, slot_utilization in enumerate(utilization)
            )
        return cls(
            scalars=tuple(scalar_metrics),
            per_slot_utilization=utilization,
        )
