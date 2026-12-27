from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, Protocol

    from lightning import LightningModule
    from torch import Tensor

    from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
        RecurrentIterationSchedule,
        RecurrentIterationScheduleSnapshot,
    )
    from emperor.layers._composition.recurrent.runtime.step import RecurrentStep

    class MonitoredRecurrentLayer(Protocol):
        step: RecurrentStep[Any]
        recurrent_iteration_schedule: RecurrentIterationSchedule
        forward: Callable[..., object]


@dataclass
class _RecurrentObservation:
    step_deltas: list[Tensor] = field(default_factory=list)
    gate_values: list[Tensor] = field(default_factory=list)

    def record_hidden_delta(
        self, previous_hidden: Tensor, output_hidden: Tensor
    ) -> None:
        hidden_delta = output_hidden.detach().float() - previous_hidden.detach().float()
        delta_by_row = hidden_delta.reshape(hidden_delta.shape[0], -1)
        self.step_deltas.append(delta_by_row.norm(dim=-1))


@dataclass(frozen=True)
class _RecurrentDiagnosticMetrics:
    actual_steps: int
    step_delta_means: Tensor
    maximum_step_delta: Tensor
    flattened_step_deltas: Tensor
    gate_values: Tensor | None

    @property
    def convergence_ratio(self) -> Tensor:
        final_delta = self.step_delta_means[-1]
        initial_delta = self.step_delta_means[0]
        return final_delta / initial_delta.clamp_min(1e-12)


@dataclass(frozen=True)
class _RecurrentTrackingContext:
    pl_module: LightningModule
    module_name: str
    metric_prefix: str
    recurrent_layer: MonitoredRecurrentLayer
    metrics: _RecurrentDiagnosticMetrics | None
    device: torch.device | str
    experiment: object | None
    global_step: int
    schedule_snapshot: RecurrentIterationScheduleSnapshot | None = None

    @property
    def gate_values(self) -> Tensor | None:
        return self.metrics.gate_values if self.metrics is not None else None

    def maximum_step_fraction(self) -> float | None:
        if self.metrics is None:
            return None
        snapshot = self.schedule_snapshot
        schedule = (
            snapshot
            if snapshot is not None
            else self.recurrent_layer.recurrent_iteration_schedule
        )
        maximum_steps = max(float(schedule.active_transition_count), 1.0)
        return self.metrics.actual_steps / maximum_steps

    def observed_schedule(self) -> RecurrentIterationScheduleSnapshot:
        iteration_schedule = self.recurrent_layer.recurrent_iteration_schedule
        return self.schedule_snapshot or iteration_schedule.snapshot()

    def settled_steps(self) -> int:
        iteration_schedule = self.recurrent_layer.recurrent_iteration_schedule
        snapshot = self.schedule_snapshot or iteration_schedule.snapshot()
        return (
            snapshot.settled_iterations * iteration_schedule.transitions_per_iteration
        )


@dataclass(frozen=True)
class _LayerGateTrackingContext:
    pl_module: LightningModule
    module_name: str
    raw_values: Tensor
    effective_values: Tensor | None
    parallel: bool = False


@dataclass(frozen=True)
class _LayerDropoutTrackingContext:
    pl_module: LightningModule
    module_name: str
    input_values: Tensor
    output_values: Tensor

    def dropped_nonzero_fraction(self) -> Tensor | None:
        nonzero_input = self.input_values != 0.0
        if not nonzero_input.any():
            return None
        dropped = (self.output_values == 0.0) & nonzero_input
        return dropped.float().sum() / nonzero_input.float().sum().clamp_min(1.0)


@dataclass(frozen=True)
class _LayerNormTrackingContext:
    pl_module: LightningModule
    module_name: str
    input_values: Tensor
    output_values: Tensor


@dataclass(frozen=True)
class _LayerActivationTrackingContext:
    pl_module: LightningModule
    module_name: str
    activation_values: Tensor


@dataclass(frozen=True)
class _LayerResidualTrackingContext:
    pl_module: LightningModule
    module_name: str
    output_values: Tensor
    input_values: Tensor
    previous_values: Tensor


@dataclass(frozen=True)
class LayerSignal:
    values: Tensor

    def signed_saturation_fraction(self) -> Tensor:
        saturated = (self.values < -0.99) | (self.values > 0.99)
        return saturated.float().mean()

    def gate_saturation_fraction(self) -> Tensor:
        saturated = (self.values < 0.01) | (self.values > 0.99)
        return saturated.float().mean()

    def composition_metrics(self, gate: Any) -> dict[str, Tensor]:
        from emperor.layers._composition.gate.config import (
            AdaptiveActivationGateConfig,
            PartialGateConfig,
            ResidualMultiplicativeGateConfig,
        )
        from emperor.layers._options import ActivationOptions

        cfg = getattr(gate, "cfg", None)
        activation = getattr(gate, "activation", None)
        values = self.values
        result = {
            "negative_fraction": (values < 0).float().mean(),
            "near_zero_fraction": (values.abs() < 0.01).float().mean(),
            "mean_magnitude": values.abs().mean(),
        }
        if isinstance(cfg, (ResidualMultiplicativeGateConfig, PartialGateConfig)):
            result["multiplier_sign_reversal"] = result["negative_fraction"]
            if isinstance(cfg, PartialGateConfig):
                fraction = gate.projection_dim / gate.output_dim
                result["modulated_fraction"] = values.new_tensor(fraction)
        elif activation is ActivationOptions.SIGMOID:
            result["effective_saturation_fraction"] = self.gate_saturation_fraction()
            if isinstance(cfg, AdaptiveActivationGateConfig):
                result["second_activation_probability"] = values.mean()
        elif activation is ActivationOptions.TANH:
            result["effective_saturation_fraction"] = self.signed_saturation_fraction()
        return result

    def norm_ratio(self, reference: Tensor) -> Tensor:
        return cast("Tensor", self.values.norm() / reference.norm().clamp_min(1e-6))


class _RecurrentDiagnostics:
    @classmethod
    def calculate(
        cls,
        observation: _RecurrentObservation,
    ) -> _RecurrentDiagnosticMetrics | None:
        step_deltas = cls.__flatten_observations(observation.step_deltas)
        if not step_deltas:
            return None
        step_delta_means = torch.stack(
            [step_delta.mean() for step_delta in step_deltas]
        )
        maximum_step_delta = torch.stack(
            [step_delta.max() for step_delta in step_deltas]
        ).max()
        gate_values = (
            torch.cat(cls.__flatten_observations(observation.gate_values))
            if observation.gate_values
            else None
        )
        return _RecurrentDiagnosticMetrics(
            actual_steps=len(step_deltas),
            step_delta_means=step_delta_means,
            maximum_step_delta=maximum_step_delta,
            flattened_step_deltas=torch.cat(step_deltas),
            gate_values=gate_values,
        )

    @staticmethod
    def __flatten_observations(values: list[Tensor]) -> list[Tensor]:
        return [value.detach().float().reshape(-1) for value in values]
