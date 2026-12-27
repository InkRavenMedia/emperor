from __future__ import annotations

from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, cast

import torch

from emperor.layers._monitoring.callbacks._hooks import LayerMonitorCallback
from emperor.layers._monitoring.diagnostics import (
    LayerSignal,
    _RecurrentDiagnostics,
    _RecurrentObservation,
    _RecurrentTrackingContext,
)
from emperor.monitoring import MonitorEmissionPolicy, MonitorTensorHistory

if TYPE_CHECKING:
    from lightning import LightningModule
    from torch import Tensor
    from torch.nn import Module

    from emperor.layers._composition.gate import GateCompositionAbstract
    from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
        RecurrentIterationScheduleSnapshot,
    )
    from emperor.layers._monitoring.diagnostics import MonitoredRecurrentLayer


@dataclass
class _RecurrentCapture:
    observations: dict[int, _RecurrentObservation] = field(
        default_factory=dict[int, _RecurrentObservation]
    )
    gate_logits: dict[int, Tensor] = field(default_factory=dict[int, torch.Tensor])

    def discard(self, layer_id: int) -> None:
        self.observations.pop(layer_id, None)
        self.gate_logits.pop(layer_id, None)


class _RecurrentStepObservers:
    def __init__(self, original: Callable[[Tensor, Tensor], None] | None) -> None:
        self.original = original
        self._callbacks: dict[
            RecurrentLayerMonitorCallback, Callable[[Tensor, Tensor], None]
        ] = {}

    def subscribe(
        self,
        monitor: RecurrentLayerMonitorCallback,
        observer: Callable[[Tensor, Tensor], None],
    ) -> None:
        self._callbacks[monitor] = observer

    def unsubscribe(self, monitor: RecurrentLayerMonitorCallback) -> bool:
        self._callbacks.pop(monitor, None)
        return not self._callbacks

    def __call__(self, previous_hidden: Tensor, output_hidden: Tensor) -> None:
        if self.original is not None:
            self.original(previous_hidden, output_hidden)
        for observer in tuple(self._callbacks.values()):
            observer(previous_hidden, output_hidden)


class RecurrentLayerMonitorCallback(LayerMonitorCallback):
    def __init__(
        self,
        log_every_n_steps: int = 100,
        history_size: int = 128,
        log_per_step_scalars: bool = False,
    ) -> None:
        super().__init__(log_every_n_steps)
        self.VALIDATOR.validate_positive_integer("history_size", history_size)
        self.history_size = history_size
        self.log_per_step_scalars = log_per_step_scalars
        self._observed_recurrent_layers: list[MonitoredRecurrentLayer] = []
        self.__completed = _RecurrentCapture()
        self.__current: ContextVar[_RecurrentCapture] | None = None
        self._delta_history: dict[str, MonitorTensorHistory] = {}
        self._emission_policy = MonitorEmissionPolicy()

    @property
    def _observations(self) -> dict[int, _RecurrentObservation]:
        return self.__completed.observations

    @property
    def _latest_gate_logits(self) -> dict[int, Tensor]:
        return self.__capture.gate_logits

    @property
    def __capture(self) -> _RecurrentCapture:
        if self.__current is None:
            return self.__completed
        return self.__current.get()

    def _attach(self, pl_module: LightningModule) -> None:
        from emperor.layers._composition.recurrent.base import (
            RecurrentCompositionAbstract,
        )

        self.__current = ContextVar("recurrent_capture", default=self.__completed)
        named_modules = cast("Iterator[tuple[str, Module]]", pl_module.named_modules())
        for module_name, recurrent_layer in named_modules:
            if not isinstance(recurrent_layer, RecurrentCompositionAbstract):
                continue
            if not recurrent_layer.supports_recurrent_diagnostics:
                continue
            monitored_layer = cast("MonitoredRecurrentLayer", recurrent_layer)
            self._delta_history[module_name] = MonitorTensorHistory(self.history_size)
            self.__attach_recurrent_gate_hook(monitored_layer, pl_module)
            self.__attach_recurrent_observer(monitored_layer)
            self._replace_method(
                monitored_layer,
                "forward",
                self.__monitored_forward,
                module_name,
                monitored_layer,
                pl_module,
                self.__current,
            )

    def __attach_recurrent_observer(
        self, recurrent_layer: MonitoredRecurrentLayer
    ) -> None:
        step = recurrent_layer.step
        observers = step.diagnostic_observer
        if not isinstance(observers, _RecurrentStepObservers):
            observers = _RecurrentStepObservers(observers)
            step.set_diagnostic_observer(observers)
        observers.subscribe(self, partial(self.__observe_step, recurrent_layer))
        self._observed_recurrent_layers.append(recurrent_layer)

    def __observe_step(
        self,
        recurrent_layer: MonitoredRecurrentLayer,
        previous_hidden: Tensor,
        output_hidden: Tensor,
    ) -> None:
        observation = self.__capture.observations.get(id(recurrent_layer))
        if observation is not None:
            self.__record_recurrent_step(
                recurrent_layer, observation, previous_hidden, output_hidden
            )

    def __attach_recurrent_gate_hook(
        self,
        recurrent_layer: MonitoredRecurrentLayer,
        pl_module: LightningModule,
    ) -> None:
        recurrent_gate = self.__recurrent_gate(recurrent_layer)
        gate_model = getattr(recurrent_gate, "model", None)
        if gate_model is None:
            return
        self._hooks.append(
            gate_model.register_forward_hook(
                partial(self.__capture_gate_logits, recurrent_layer, pl_module)
            )
        )

    @staticmethod
    def __recurrent_gate(
        recurrent_layer: MonitoredRecurrentLayer,
    ) -> GateCompositionAbstract | None:
        pipeline = getattr(recurrent_layer, "pipeline", None)
        return pipeline.postprocessing.gate if pipeline is not None else None

    def __monitored_forward(
        self,
        module_name: str,
        recurrent_layer: MonitoredRecurrentLayer,
        pl_module: LightningModule,
        current: ContextVar[_RecurrentCapture],
        original_forward: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        layer_id = id(recurrent_layer)
        self.__completed.discard(layer_id)
        capture = _RecurrentCapture()
        token = current.set(capture)
        try:
            if not self._should_sample(pl_module):
                return original_forward(*args, **kwargs)

            observation = _RecurrentObservation()
            capture.observations[layer_id] = observation
            snapshot = recurrent_layer.recurrent_iteration_schedule.snapshot()
            output = original_forward(*args, **kwargs)
            self.__emit_observation(
                pl_module, module_name, recurrent_layer, observation, snapshot
            )
            self._observations[layer_id] = observation
            return output
        finally:
            current.reset(token)

    def __record_recurrent_step(
        self,
        recurrent_layer: MonitoredRecurrentLayer,
        observation: _RecurrentObservation,
        previous_hidden: Tensor,
        output_hidden: Tensor,
    ) -> None:
        observation.record_hidden_delta(previous_hidden, output_hidden)
        gate_logits = self._latest_gate_logits.pop(id(recurrent_layer), None)
        if gate_logits is None:
            return
        effective_gate_values = self.__effective_recurrent_gate_values(
            recurrent_layer,
            gate_logits.detach().float(),
        )
        observation.gate_values.append(effective_gate_values.reshape(-1))

    @staticmethod
    def __effective_recurrent_gate_values(
        recurrent_layer: MonitoredRecurrentLayer,
        gate_logits: Tensor,
    ) -> Tensor:
        recurrent_gate = RecurrentLayerMonitorCallback.__recurrent_gate(recurrent_layer)
        if recurrent_gate is None or not hasattr(recurrent_gate, "effective_values"):
            return torch.sigmoid(gate_logits)
        return recurrent_gate.effective_values(gate_logits)

    def __capture_gate_logits(
        self,
        recurrent_layer: MonitoredRecurrentLayer,
        pl_module: LightningModule,
        _gate_model: Module,
        _inputs: tuple[object, ...],
        output: object,
    ) -> None:
        if (
            not self._should_sample(pl_module)
            or not recurrent_layer.step.diagnostic_observation_enabled
        ):
            return
        gate_logits = self.hidden_tensor(output)
        if gate_logits is not None:
            self._latest_gate_logits[id(recurrent_layer)] = gate_logits.detach()

    def __emit_observation(
        self,
        pl_module: LightningModule,
        module_name: str,
        recurrent_layer: MonitoredRecurrentLayer,
        observation: _RecurrentObservation,
        schedule_snapshot: RecurrentIterationScheduleSnapshot | None = None,
    ) -> None:
        if schedule_snapshot is None:
            schedule_snapshot = recurrent_layer.recurrent_iteration_schedule.snapshot()
        context = _RecurrentTrackingContext(
            pl_module=pl_module,
            module_name=module_name,
            metric_prefix=f"{module_name}/recurrent",
            recurrent_layer=recurrent_layer,
            schedule_snapshot=schedule_snapshot,
            metrics=_RecurrentDiagnostics.calculate(observation),
            device=getattr(pl_module, "device", torch.device("cpu")),
            experiment=getattr(
                getattr(pl_module, "logger", None),
                "experiment",
                None,
            ),
            global_step=getattr(pl_module, "global_step", 0),
        )
        self.__track_recurrent_diagnostics(context)

    def __track_recurrent_diagnostics(
        self,
        context: _RecurrentTrackingContext,
    ) -> None:
        self.__track_actual_steps(context)
        self.__track_hidden_delta_mean(context)
        self.__track_maximum_hidden_delta(context)
        self.__track_final_hidden_delta(context)
        self.__track_convergence_ratio(context)
        self.__track_maximum_step_fraction(context)
        self.__track_settled_steps(context)
        self.__track_active_steps(context)
        self.__track_depth_transition_active(context)
        self.__track_depth_transition_weight(context)
        self.__track_per_step_hidden_delta_mean(context)
        self.__track_gate_open_mean(context)
        self.__track_gate_open_fraction(context)
        self.__track_gate_saturation_fraction(context)
        self.__track_hidden_delta_history(context)
        self.__track_hidden_delta_histogram(context)
        self.__track_hidden_delta_heatmap(context)

    @staticmethod
    def __track_actual_steps(context: _RecurrentTrackingContext) -> None:
        actual_steps = (
            context.metrics.actual_steps if context.metrics is not None else 0
        )
        context.pl_module.log(
            f"{context.metric_prefix}/actual_steps",
            torch.tensor(float(actual_steps), device=context.device),
        )

    @staticmethod
    def __track_hidden_delta_mean(context: _RecurrentTrackingContext) -> None:
        if context.metrics is None:
            return
        context.pl_module.log(
            f"{context.metric_prefix}/hidden_delta_mean",
            context.metrics.step_delta_means.mean(),
        )

    @staticmethod
    def __track_maximum_hidden_delta(context: _RecurrentTrackingContext) -> None:
        if context.metrics is None:
            return
        context.pl_module.log(
            f"{context.metric_prefix}/hidden_delta_max",
            context.metrics.maximum_step_delta,
        )

    @staticmethod
    def __track_final_hidden_delta(context: _RecurrentTrackingContext) -> None:
        if context.metrics is None:
            return
        context.pl_module.log(
            f"{context.metric_prefix}/hidden_delta_final",
            context.metrics.step_delta_means[-1],
        )

    @staticmethod
    def __track_convergence_ratio(context: _RecurrentTrackingContext) -> None:
        if context.metrics is None:
            return
        context.pl_module.log(
            f"{context.metric_prefix}/convergence_ratio",
            context.metrics.convergence_ratio,
        )

    @staticmethod
    def __track_maximum_step_fraction(context: _RecurrentTrackingContext) -> None:
        fraction = context.maximum_step_fraction()
        if fraction is None:
            return
        context.pl_module.log(
            f"{context.metric_prefix}/max_step_fraction",
            torch.tensor(fraction, device=context.device),
        )

    @staticmethod
    def __track_settled_steps(context: _RecurrentTrackingContext) -> None:
        settled_steps = context.settled_steps()
        context.pl_module.log(
            f"{context.metric_prefix}/settled_steps",
            torch.tensor(float(settled_steps), device=context.device),
        )

    @staticmethod
    def __track_active_steps(context: _RecurrentTrackingContext) -> None:
        schedule_snapshot = context.observed_schedule()
        context.pl_module.log(
            f"{context.metric_prefix}/active_steps",
            torch.tensor(
                float(schedule_snapshot.active_transition_count),
                device=context.device,
            ),
        )

    @staticmethod
    def __track_depth_transition_active(
        context: _RecurrentTrackingContext,
    ) -> None:
        schedule_snapshot = context.observed_schedule()
        context.pl_module.log(
            f"{context.metric_prefix}/depth_transition_active",
            torch.tensor(
                float(schedule_snapshot.transitioning),
                device=context.device,
            ),
        )

    @staticmethod
    def __track_depth_transition_weight(
        context: _RecurrentTrackingContext,
    ) -> None:
        schedule_snapshot = context.observed_schedule()
        context.pl_module.log(
            f"{context.metric_prefix}/depth_transition_weight",
            torch.tensor(
                schedule_snapshot.transition_weight,
                device=context.device,
            ),
        )

    def __track_per_step_hidden_delta_mean(
        self,
        context: _RecurrentTrackingContext,
    ) -> None:
        if not self.log_per_step_scalars or context.metrics is None:
            return
        for step_index, mean_delta in enumerate(context.metrics.step_delta_means):
            context.pl_module.log(
                f"{context.metric_prefix}/step_{step_index}/hidden_delta_mean",
                mean_delta,
            )

    @staticmethod
    def __track_gate_open_mean(context: _RecurrentTrackingContext) -> None:
        gate_values = context.gate_values
        if gate_values is None:
            return
        gate = RecurrentLayerMonitorCallback.__recurrent_gate(context.recurrent_layer)
        if getattr(gate, "uses_source", False):
            metrics = LayerSignal(gate_values).composition_metrics(gate)
            metrics["effective_mean"] = gate_values.mean()
            metrics["effective_var"] = gate_values.var(unbiased=False)
            metrics["positive_fraction"] = (gate_values > 0).float().mean()
            for name, value in metrics.items():
                context.pl_module.log(f"{context.metric_prefix}/gate/{name}", value)
            return
        context.pl_module.log(
            f"{context.metric_prefix}/gate/open_mean",
            gate_values.mean(),
        )

    @staticmethod
    def __track_gate_open_fraction(context: _RecurrentTrackingContext) -> None:
        gate_values = context.gate_values
        if gate_values is None:
            return
        gate = RecurrentLayerMonitorCallback.__recurrent_gate(context.recurrent_layer)
        if getattr(gate, "uses_source", False):
            return
        context.pl_module.log(
            f"{context.metric_prefix}/gate/open_fraction",
            (gate_values > 0.5).float().mean(),
        )

    @staticmethod
    def __track_gate_saturation_fraction(
        context: _RecurrentTrackingContext,
    ) -> None:
        gate_values = context.gate_values
        if gate_values is None:
            return
        gate = RecurrentLayerMonitorCallback.__recurrent_gate(context.recurrent_layer)
        if getattr(gate, "uses_source", False):
            return
        context.pl_module.log(
            f"{context.metric_prefix}/gate/saturation_fraction",
            LayerSignal(gate_values).gate_saturation_fraction(),
        )

    def __track_hidden_delta_history(
        self,
        context: _RecurrentTrackingContext,
    ) -> None:
        if context.metrics is None:
            return
        self._delta_history[context.module_name].append(
            context.metrics.step_delta_means
        )

    def __track_hidden_delta_histogram(
        self,
        context: _RecurrentTrackingContext,
    ) -> None:
        if context.metrics is None or context.experiment is None:
            return
        self._emission_policy.emit_histogram(
            context.experiment,
            f"{context.metric_prefix}/histogram/hidden_delta",
            context.metrics.flattened_step_deltas,
            context.global_step,
        )

    def __track_hidden_delta_heatmap(
        self,
        context: _RecurrentTrackingContext,
    ) -> None:
        if context.metrics is None or context.experiment is None:
            return
        self._emission_policy.emit_history_heatmap(
            context.experiment,
            f"{context.metric_prefix}/heatmap/hidden_delta_by_step",
            self._delta_history[context.module_name],
            context.global_step,
        )

    def _cleanup(self) -> None:
        super()._cleanup()
        for recurrent_layer in self._observed_recurrent_layers:
            step = recurrent_layer.step
            observers = step.diagnostic_observer
            if isinstance(observers, _RecurrentStepObservers) and observers.unsubscribe(
                self
            ):
                step.set_diagnostic_observer(observers.original)
        self._observed_recurrent_layers.clear()
        self.__current = None
        self._observations.clear()
        self._delta_history.clear()
        self._latest_gate_logits.clear()
        self._emission_policy.clear()
