from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F

from .metrics import _MonitorMetric

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


AdaptiveParameterSlot = Literal["weight", "diagonal", "bias", "mask"]


@dataclass(frozen=True)
class AdaptiveParameterObservation:
    output: Tensor
    base: Tensor | None
    delta: Tensor | None

    @classmethod
    def capture(
        cls,
        inputs: tuple[object, ...],
        output: Tensor,
    ) -> AdaptiveParameterObservation:
        detached_output = output.detach()
        base = inputs[0].detach() if inputs and torch.is_tensor(inputs[0]) else None
        delta = detached_output - base if base is not None else None
        return cls(output=detached_output, base=base, delta=delta)

    def output_metrics(self) -> tuple[_MonitorMetric, ...]:
        output = self.output.float()
        return (
            _MonitorMetric("output_mean", output.mean()),
            _MonitorMetric("output_var", output.var(unbiased=False)),
            _MonitorMetric("output_min", output.min()),
            _MonitorMetric("output_max", output.max()),
            _MonitorMetric("output_l2_norm", output.norm()),
            _MonitorMetric("output_max_abs", output.abs().max()),
        )

    def base_and_delta_metrics(self) -> tuple[_MonitorMetric, ...]:
        metrics: list[_MonitorMetric] = []
        base = self.base.float() if self.base is not None else None
        delta = self.delta.float() if self.delta is not None else None
        if base is not None:
            metrics.extend(
                (
                    _MonitorMetric("base_mean", base.mean()),
                    _MonitorMetric("base_var", base.var(unbiased=False)),
                )
            )
        if delta is not None:
            metrics.extend(
                (
                    _MonitorMetric("delta_mean", delta.mean()),
                    _MonitorMetric("delta_var", delta.var(unbiased=False)),
                    _MonitorMetric("delta_l2_norm", delta.norm()),
                )
            )
        if base is not None and delta is not None:
            metrics.append(
                _MonitorMetric(
                    "relative_delta_norm",
                    delta.norm() / base.norm().clamp_min(1e-6),
                )
            )
        return tuple(metrics)

    def input_adaptivity_metrics(self) -> tuple[_MonitorMetric, ...]:
        adaptivity_values = self.delta if self.delta is not None else self.output
        if adaptivity_values.dim() == 0 or adaptivity_values.shape[0] < 2:
            return ()
        batch_size = adaptivity_values.shape[0]
        per_sample_values = adaptivity_values.float().reshape(batch_size, -1)
        centroid = per_sample_values.mean(dim=0)
        centered_values = per_sample_values - centroid
        return (
            _MonitorMetric(
                "cross_sample_std",
                centered_values.pow(2).mean().sqrt(),
            ),
            _MonitorMetric(
                "adaptivity_ratio",
                centered_values.norm() / per_sample_values.norm().clamp_min(1e-12),
            ),
            _MonitorMetric(
                "centroid_cosine_mean",
                self.__mean_cosine_to_centroid(per_sample_values, centroid),
            ),
        )

    @staticmethod
    def __mean_cosine_to_centroid(
        per_sample_values: Tensor,
        centroid: Tensor,
    ) -> Tensor:
        normalized_samples = F.normalize(per_sample_values, dim=1)
        normalized_centroid = F.normalize(centroid, dim=0)
        return (normalized_samples @ normalized_centroid).mean()

    def effective_scale_metrics(
        self,
        slot: AdaptiveParameterSlot,
        option: Module,
    ) -> tuple[_MonitorMetric, ...]:
        if (
            slot != "bias"
            or self.base is None
            or not self.__uses_multiplicative_bias_scale(option)
        ):
            return ()
        base_values = self.base.float()
        if torch.any(base_values.abs() <= 1e-6):
            return ()
        effective_scale = self.output.float() / base_values
        return (
            _MonitorMetric("effective_scale_mean", effective_scale.mean()),
            _MonitorMetric(
                "effective_scale_var",
                effective_scale.var(unbiased=False),
            ),
        )

    @staticmethod
    def __uses_multiplicative_bias_scale(option: Module) -> bool:
        from emperor.augmentations.adaptive_parameters._biases.variants.affine import (
            AffineTransformDynamicBias,
        )
        from emperor.augmentations.adaptive_parameters._biases.variants.multiplicative import (
            MultiplicativeDynamicBias,
        )

        return isinstance(
            option, (AffineTransformDynamicBias, MultiplicativeDynamicBias)
        )

    def mask_metrics(
        self,
        slot: AdaptiveParameterSlot,
    ) -> tuple[_MonitorMetric, ...]:
        if slot != "mask" or self.base is None:
            return ()
        output = self.output.float()
        base = self.base.float()
        return (
            _MonitorMetric(
                "relative_output_norm",
                output.norm() / base.norm().clamp_min(1e-6),
            ),
            _MonitorMetric(
                "attenuated_fraction",
                (output.abs() < base.abs()).float().mean(),
            ),
            _MonitorMetric(
                "near_zero_fraction",
                (output.abs() <= 1e-6).float().mean(),
            ),
        )

    def histogram_metrics(self) -> tuple[_MonitorMetric, ...]:
        metrics = [_MonitorMetric("output", self.output)]
        if self.delta is not None:
            metrics.append(_MonitorMetric("delta", self.delta))
        return tuple(metrics)


@dataclass(frozen=True)
class AdaptiveParameterDiagnosticFacts:
    scalars: tuple[_MonitorMetric, ...]
    histograms: tuple[_MonitorMetric, ...]

    @classmethod
    def collect(
        cls,
        slot: AdaptiveParameterSlot,
        option: Module,
        observation: AdaptiveParameterObservation,
        *,
        include_internal_stats: bool,
        include_histograms: bool,
        suppress_input_adaptivity: bool = False,
    ) -> AdaptiveParameterDiagnosticFacts:
        scalar_metrics = [
            *observation.output_metrics(),
            *observation.base_and_delta_metrics(),
        ]
        if not suppress_input_adaptivity:
            scalar_metrics.extend(observation.input_adaptivity_metrics())
        if include_internal_stats:
            scalar_metrics.extend(
                (
                    *cls.__weight_internal_metrics(slot, option),
                    *cls.__weight_bank_metrics(slot, option),
                    *observation.effective_scale_metrics(slot, option),
                    *observation.mask_metrics(slot),
                )
            )
        histogram_metrics = (
            observation.histogram_metrics() if include_histograms else ()
        )
        return cls(
            scalars=tuple(scalar_metrics),
            histograms=histogram_metrics,
        )

    @staticmethod
    def __weight_internal_metrics(
        slot: AdaptiveParameterSlot,
        option: Module,
    ) -> tuple[_MonitorMetric, ...]:
        if slot != "weight":
            return ()
        metrics: list[_MonitorMetric] = []
        decay_policy = getattr(option, "_decay_policy", None)
        normalization_policy = getattr(option, "normalization_policy", None)
        for metric_owner, attribute_name in (
            (decay_policy, "decay_step"),
            (decay_policy, "warmup_step"),
            (normalization_policy, "scale"),
            (normalization_policy, "clamp_limit"),
        ):
            value = getattr(metric_owner, attribute_name, None)
            if torch.is_tensor(value):
                metrics.append(
                    _MonitorMetric(
                        attribute_name,
                        value.detach().float().mean(),
                    )
                )
        return tuple(metrics)

    @staticmethod
    def __weight_bank_metrics(
        slot: AdaptiveParameterSlot,
        option: Module,
    ) -> tuple[_MonitorMetric, ...]:
        if slot not in ("weight", "bias"):
            return ()
        weight_bank = getattr(option, "weight_bank", None)
        if weight_bank is None:
            weight_bank = getattr(option, "parameter_bank", None)
        if not torch.is_tensor(weight_bank):
            return ()
        weight_bank_values = weight_bank.detach().float()
        return (
            _MonitorMetric("weight_bank_mean", weight_bank_values.mean()),
            _MonitorMetric(
                "weight_bank_var",
                weight_bank_values.var(unbiased=False),
            ),
            _MonitorMetric(
                "weight_bank_l2_norm",
                weight_bank_values.norm(),
            ),
        )
