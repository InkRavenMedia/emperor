from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, cast

from lightning.pytorch.callbacks import Callback
from torch import Tensor

from emperor.monitoring import (
    MonitorEmissionPolicy,
    MonitorTensorHistory,
)
from emperor.neuron._monitoring.diagnostics import (
    EntryRoutingMetrics,
    NeuronDiagnostics,
    NeuronObservation,
    RouteDiagnosticMetrics,
    StructureMetrics,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from lightning import LightningModule, Trainer
    from torch import nn

    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._neuron.core import Neuron
    from emperor.neuron._trace import NeuronClusterTrace
    from emperor.transformer import (
        TransformerDecoderLayerState,
        TransformerEncoderLayerState,
    )

    SequenceState = TransformerDecoderLayerState | TransformerEncoderLayerState
    ClusterOutput = (
        tuple[Tensor, Tensor]
        | tuple[Tensor, Tensor, NeuronClusterTrace]
        | SequenceState
        | tuple[SequenceState, NeuronClusterTrace]
    )

_TrackedValue = TypeVar("_TrackedValue")


@dataclass(frozen=True)
class _NeuronTrackingContext:
    pl_module: LightningModule
    module_name: str
    cluster: NeuronCluster
    structure: StructureMetrics
    growth_events: float
    pruning_events: float
    observation: NeuronObservation | None
    route_metrics: RouteDiagnosticMetrics | None
    entry_routing_metrics: EntryRoutingMetrics | None
    experiment: object | None
    global_step: int


class _ForwardReplacement:
    def __init__(
        self,
        *,
        cluster: NeuronCluster,
        module_name: str,
        pl_module: LightningModule,
        is_capture_step: Callable[[LightningModule], bool],
        observations: dict[str, NeuronObservation],
        observation_steps: dict[str, int],
    ) -> None:
        self.cluster = cluster
        self.module_name = module_name
        self.__pl_module = pl_module
        self.__is_capture_step = is_capture_step
        self.__observations = observations
        self.__observation_steps = observation_steps
        self.__original_forward = cluster.forward
        self.__had_instance_forward = "forward" in cluster.__dict__
        self.__original_instance_forward = cluster.__dict__.get("forward")

    def __call__(
        self,
        input: Tensor | SequenceState,
        return_trace: bool = False,
    ) -> ClusterOutput:
        self.__observations.pop(self.module_name, None)
        self.__observation_steps.pop(self.module_name, None)
        if not self.__is_capture_step(self.__pl_module):
            return self.__original_forward(input, return_trace=return_trace)

        previous_loss = getattr(input, "loss", None)
        incoming_loss = (
            previous_loss.detach().clone()
            if isinstance(previous_loss, Tensor)
            else None
        )
        traced_output = self.__original_forward(input, return_trace=True)
        if isinstance(input, Tensor):
            routed, auxiliary_loss, trace = cast(
                "tuple[Tensor, Tensor, NeuronClusterTrace]", traced_output
            )
            output = (routed, auxiliary_loss)
        else:
            output, trace = cast(
                "tuple[SequenceState, NeuronClusterTrace]", traced_output
            )
            auxiliary_loss = (
                output.loss if output.loss is not None else output.hidden.new_zeros(())
            )
        self.__observations[self.module_name] = NeuronObservation.capture(
            trace, auxiliary_loss, incoming_loss, shared_trace=return_trace
        )
        self.__observation_steps[self.module_name] = (
            int(getattr(self.__pl_module, "global_step", 0)) + 1
        )
        if return_trace:
            return traced_output
        return output

    def restore(self) -> None:
        if self.cluster.__dict__.get("forward") is not self:
            return
        if self.__had_instance_forward:
            self.cluster.__dict__["forward"] = self.__original_instance_forward
        else:
            self.cluster.__dict__.pop("forward", None)


class NeuronClusterMonitorCallback(Callback):
    _OWNER_ATTRIBUTE = "_emperor_neuron_monitor_callback_owner"

    def __init__(
        self,
        log_every_n_steps: int = 100,
        history_size: int = 128,
    ) -> None:
        super().__init__()
        self.__validate_positive("log_every_n_steps", log_every_n_steps)
        self.__validate_positive("history_size", history_size)
        self.log_every_n_steps = log_every_n_steps
        self.history_size = history_size
        self._clusters: list[tuple[str, NeuronCluster]] = []
        self._forward_replacements: list[_ForwardReplacement] = []
        self._latest_observations: dict[str, NeuronObservation] = {}
        self._latest_observation_steps: dict[str, int] = {}
        self._survival_history: dict[str, MonitorTensorHistory] = {}
        self._previous_neuron_names: dict[str, dict[str, Neuron]] = {}
        self._pending_growth_events: dict[str, int] = {}
        self._pending_pruning_events: dict[str, int] = {}
        self._emission_policy = MonitorEmissionPolicy()
        self._last_emitted_step = 0

    @staticmethod
    def __validate_positive(option_name: str, value: object) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{option_name} must be a positive integer, "
                f"received {type(value).__name__}."
            )
        if value <= 0:
            raise ValueError(f"{option_name} must be greater than 0.")

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__cleanup()
        self._last_emitted_step = int(getattr(pl_module, "global_step", 0))
        try:
            self.__refresh_clusters(pl_module)
        except Exception:
            self.__cleanup()
            raise

    def __refresh_clusters(self, pl_module: LightningModule) -> None:
        from emperor.neuron._cluster.model import NeuronCluster

        modules = cast("Iterable[tuple[str, nn.Module]]", pl_module.named_modules())
        names = {
            child: path for path, child in modules if isinstance(child, NeuronCluster)
        }
        # Check for conflicting owners before changing any wrappers or counters.
        for cluster in names:
            owner = cluster.__dict__.get(self._OWNER_ATTRIBUTE)
            if cluster.beam_width == 1 and owner is not None and owner is not self:
                raise RuntimeError(
                    "NeuronCluster is already monitored by another "
                    "NeuronClusterMonitorCallback."
                )
        if self._clusters:
            self.__retain_live_clusters(names)
        self._clusters = [(name, cluster) for cluster, name in names.items()]
        for module_name, cluster in self._clusters:
            if module_name in self._previous_neuron_names:
                continue
            self._survival_history[module_name] = MonitorTensorHistory(
                self.history_size, normalization="unit_interval"
            )
            self._previous_neuron_names[module_name] = dict(cluster.cluster.items())
            self._pending_growth_events[module_name] = 0
            self._pending_pruning_events[module_name] = 0
            if cluster.beam_width == 1:
                self.__wrap_cluster_forward(module_name, cluster, pl_module)

    def __retain_live_clusters(self, names: dict[NeuronCluster, str]) -> None:
        # A shared child can survive pruning under a different registered path.
        retained = {
            old: names[child] for old, child in self._clusters if child in names
        }
        self.__retain_values(self._latest_observations, retained)
        self.__retain_values(self._latest_observation_steps, retained)
        self.__retain_values(self._survival_history, retained)
        self.__retain_values(self._previous_neuron_names, retained)
        self.__retain_values(self._pending_growth_events, retained)
        self.__retain_values(self._pending_pruning_events, retained)
        wrappers: list[_ForwardReplacement] = []
        for wrapper in self._forward_replacements:
            if wrapper.cluster in names:
                wrapper.module_name = names[wrapper.cluster]
                wrappers.append(wrapper)
            else:
                self.__release_forward(wrapper)
        self._forward_replacements = wrappers

    @staticmethod
    def __retain_values(
        values: dict[str, _TrackedValue], retained: dict[str, str]
    ) -> None:
        # Keep the dictionary objects shared with already installed forwards.
        live = {
            retained[name]: value for name, value in values.items() if name in retained
        }
        values.clear()
        values.update(live)

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._last_emitted_step = int(pl_module.global_step)

    def __wrap_cluster_forward(
        self,
        module_name: str,
        cluster: NeuronCluster,
        pl_module: LightningModule,
    ) -> None:
        replacement = _ForwardReplacement(
            cluster=cluster,
            module_name=module_name,
            pl_module=pl_module,
            is_capture_step=self.__is_capture_step,
            observations=self._latest_observations,
            observation_steps=self._latest_observation_steps,
        )
        cluster.__dict__[self._OWNER_ATTRIBUTE] = self
        cluster.forward = replacement
        self._forward_replacements.append(replacement)

    def __is_capture_step(self, pl_module: LightningModule) -> bool:
        if not pl_module.training:
            return False
        global_step = getattr(pl_module, "global_step", 0)
        return (global_step + 1) % self.log_every_n_steps == 0

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        for name, cluster in self._clusters:
            if cluster.cluster.items() != self._previous_neuron_names[name].items():
                self.__observe_topology_events(pl_module)
                break
        global_step = getattr(pl_module, "global_step", 0)
        if (
            global_step <= self._last_emitted_step
            or global_step % self.log_every_n_steps != 0
        ):
            return
        for module_name, cluster in self._clusters:
            context = self.__build_tracking_context(
                pl_module,
                module_name,
                cluster,
            )
            self.__track_neuron_cluster_diagnostics(context)
            self._pending_growth_events[module_name] = 0
            self._pending_pruning_events[module_name] = 0
        self._last_emitted_step = global_step

    def __observe_topology_events(self, pl_module: LightningModule) -> None:
        # A replacement at the same coordinate can change the monitored
        # children without affecting the growth or pruning counts.
        events: dict[NeuronCluster, tuple[int, int]] = {}
        nested = False
        for module_name, cluster in self._clusters:
            current = cluster.cluster
            previous = self._previous_neuron_names[module_name]
            if current.items() == previous.items():
                continue
            changed = current.items() ^ previous.items()
            growth = sum(name not in previous for name, _ in changed)
            pruning = sum(name not in current for name, _ in changed)
            events[cluster] = (growth, pruning)
            nested = nested or self.__contains_cluster(changed)
        if nested:
            self.__refresh_clusters(pl_module)
        for module_name, cluster in self._clusters:
            if cluster in events:
                growth, pruning = events[cluster]
                self._pending_growth_events[module_name] += growth
                self._pending_pruning_events[module_name] += pruning
                self._previous_neuron_names[module_name] = dict(cluster.cluster.items())

    @staticmethod
    def __contains_cluster(sites: set[tuple[str, Neuron]]) -> bool:
        from emperor.neuron._cluster.model import NeuronCluster

        return any(
            isinstance(child, NeuronCluster)
            for _, site in sites
            for child in site.modules()
        )

    def __build_tracking_context(
        self,
        pl_module: LightningModule,
        module_name: str,
        cluster: NeuronCluster,
    ) -> _NeuronTrackingContext:
        global_step = int(getattr(pl_module, "global_step", 0))
        current_observation = self.__consume_observation(module_name, global_step)
        route_metrics = (
            NeuronDiagnostics.calculate_route(current_observation.trace)
            if current_observation is not None
            else None
        )
        return _NeuronTrackingContext(
            pl_module=pl_module,
            module_name=module_name,
            cluster=cluster,
            structure=NeuronDiagnostics.calculate_structure(cluster),
            growth_events=float(self._pending_growth_events.get(module_name, 0)),
            pruning_events=float(self._pending_pruning_events.get(module_name, 0)),
            observation=current_observation,
            route_metrics=route_metrics,
            entry_routing_metrics=(
                NeuronDiagnostics.calculate_entry_routing(current_observation.trace)
                if current_observation is not None
                else None
            ),
            experiment=getattr(
                getattr(pl_module, "logger", None),
                "experiment",
                None,
            ),
            global_step=global_step,
        )

    def __consume_observation(
        self, module_name: str, global_step: int
    ) -> NeuronObservation | None:
        observation_step = self._latest_observation_steps.get(module_name)
        if observation_step is None or observation_step > global_step:
            return None
        self._latest_observation_steps.pop(module_name)
        observation = self._latest_observations.pop(module_name)
        return observation if observation_step == global_step else None

    def __track_neuron_cluster_diagnostics(
        self,
        context: _NeuronTrackingContext,
    ) -> None:
        self.__track_neuron_count(context)
        self.__track_cluster_capacity(context)
        self.__track_cluster_fill_fraction(context)
        self.__track_growth_events(context)
        self.__track_pruning_events(context)
        self.__track_growth_pressure_mean(context)
        self.__track_growth_pressure_maximum(context)
        self.__track_total_growths(context)
        self.__track_growth_budget_remaining(context)
        self.__track_growth_cooldown_remaining(context)
        self.__track_pruning_pressure_mean(context)
        self.__track_pruning_pressure_maximum(context)
        self.__track_auxiliary_loss(context)
        self.__track_route_depth_mean(context)
        self.__track_route_depth_maximum(context)
        self.__track_recurrent_steps(context)
        self.__track_escape_fraction(context)
        self.__track_valid_fraction(context)
        self.__track_halted_fraction(context)
        self.__track_winner_act(context)
        self.__track_active_neuron_count(context)
        self.__track_entry_routing_entropy(context)
        self.__track_marginal_entry_routing_entropy(context)
        self.__track_routing_coefficient_of_variation(context)
        self.__track_survival_history(context)
        self.__track_route_depth_histogram(context)
        self.__track_survival_heatmap(context)
        self.__track_neuron_utilization_heatmap(context)

    @staticmethod
    def __track_neuron_count(context: _NeuronTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/cluster/neuron_count",
            context.structure.neuron_count,
        )

    @staticmethod
    def __track_cluster_capacity(context: _NeuronTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/cluster/capacity",
            context.structure.capacity,
        )

    @staticmethod
    def __track_cluster_fill_fraction(context: _NeuronTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/cluster/fill_fraction",
            context.structure.fill_fraction,
        )

    @staticmethod
    def __track_growth_events(context: _NeuronTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/cluster/growth/events",
            context.growth_events,
        )

    @staticmethod
    def __track_pruning_events(context: _NeuronTrackingContext) -> None:
        context.pl_module.log(
            f"{context.module_name}/cluster/pruning/events",
            context.pruning_events,
        )

    @staticmethod
    def __track_growth_pressure_mean(context: _NeuronTrackingContext) -> None:
        if context.structure.growth_pressure is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/growth/pressure_mean",
            context.structure.growth_pressure.mean(),
        )

    @staticmethod
    def __track_growth_pressure_maximum(context: _NeuronTrackingContext) -> None:
        if context.structure.growth_pressure is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/growth/pressure_max",
            context.structure.growth_pressure.max(),
        )

    @staticmethod
    def __track_total_growths(context: _NeuronTrackingContext) -> None:
        if context.structure.total_growths is not None:
            context.pl_module.log(
                f"{context.module_name}/cluster/growth/total_growths",
                context.structure.total_growths,
            )

    @staticmethod
    def __track_growth_budget_remaining(context: _NeuronTrackingContext) -> None:
        if context.structure.budget_remaining is not None:
            context.pl_module.log(
                f"{context.module_name}/cluster/growth/budget_remaining",
                context.structure.budget_remaining,
            )

    @staticmethod
    def __track_growth_cooldown_remaining(context: _NeuronTrackingContext) -> None:
        if context.structure.cooldown_remaining is not None:
            context.pl_module.log(
                f"{context.module_name}/cluster/growth/cooldown_remaining",
                context.structure.cooldown_remaining,
            )

    @staticmethod
    def __track_pruning_pressure_mean(context: _NeuronTrackingContext) -> None:
        if context.structure.pruning_pressure is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/pruning/pressure_mean",
            context.structure.pruning_pressure.mean(),
        )

    @staticmethod
    def __track_pruning_pressure_maximum(context: _NeuronTrackingContext) -> None:
        if context.structure.pruning_pressure is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/pruning/pressure_max",
            context.structure.pruning_pressure.max(),
        )

    @staticmethod
    def __track_auxiliary_loss(context: _NeuronTrackingContext) -> None:
        if (
            context.observation is None
            or context.observation.auxiliary_loss.numel() == 0
        ):
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/loss/auxiliary_loss",
            context.observation.auxiliary_loss.float().mean(),
        )

    @staticmethod
    def __track_route_depth_mean(context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/route/depth_mean",
            context.route_metrics.route_depth.mean(),
        )

    @staticmethod
    def __track_route_depth_maximum(context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/route/depth_max",
            context.route_metrics.route_depth.max(),
        )

    @staticmethod
    def __track_recurrent_steps(context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/route/recurrent_steps",
            context.route_metrics.recurrent_steps,
        )

    @staticmethod
    def __track_escape_fraction(context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/route/escape_fraction",
            context.route_metrics.escape_fraction,
        )

    @staticmethod
    def __track_valid_fraction(context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/route/valid_fraction",
            context.route_metrics.valid_fraction,
        )

    @staticmethod
    def __track_halted_fraction(context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/route/halted_fraction",
            context.route_metrics.halted_fraction,
        )

    @staticmethod
    def __track_winner_act(context: _NeuronTrackingContext) -> None:
        if context.observation is None:
            return
        metrics = NeuronDiagnostics.calculate_winner_act(context.observation.trace)
        for name, value in metrics.items():
            context.pl_module.log(f"{context.module_name}/cluster/route/{name}", value)

    @staticmethod
    def __track_active_neuron_count(context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/route/active_neuron_count",
            context.route_metrics.active_neuron_count,
        )

    @staticmethod
    def __track_entry_routing_entropy(context: _NeuronTrackingContext) -> None:
        if context.entry_routing_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/entry/routing_entropy",
            context.entry_routing_metrics.mean_entropy,
        )

    @staticmethod
    def __track_marginal_entry_routing_entropy(
        context: _NeuronTrackingContext,
    ) -> None:
        if context.entry_routing_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/entry/routing_entropy_marginal",
            context.entry_routing_metrics.marginal_entropy,
        )

    @staticmethod
    def __track_routing_coefficient_of_variation(
        context: _NeuronTrackingContext,
    ) -> None:
        if context.entry_routing_metrics is None:
            return
        context.pl_module.log(
            f"{context.module_name}/cluster/entry/routing_coefficient_of_variation",
            context.entry_routing_metrics.coefficient_of_variation,
        )

    def __track_survival_history(self, context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None or context.experiment is None:
            return
        self._survival_history[context.module_name].append(
            context.route_metrics.survival
        )

    def __track_route_depth_histogram(self, context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None or context.experiment is None:
            return
        self._emission_policy.emit_histogram(
            context.experiment,
            f"{context.module_name}/cluster/histogram/route_depth",
            context.route_metrics.route_depth,
            context.global_step,
        )

    def __track_survival_heatmap(self, context: _NeuronTrackingContext) -> None:
        if context.route_metrics is None or context.experiment is None:
            return
        self._emission_policy.emit_history_heatmap(
            context.experiment,
            f"{context.module_name}/cluster/heatmap/survival",
            self._survival_history[context.module_name],
            context.global_step,
        )

    def __track_neuron_utilization_heatmap(
        self,
        context: _NeuronTrackingContext,
    ) -> None:
        if (
            context.route_metrics is None
            or context.observation is None
            or context.experiment is None
            or not callable(getattr(context.experiment, "add_image", None))
            or not self._emission_policy.should_emit_media(context.global_step)
        ):
            return
        normalized_utilization_grid = NeuronDiagnostics.neuron_utilization(
            context.observation.trace,
            context.cluster.x_axis_total_neurons,
            context.cluster.y_axis_total_neurons,
        )
        self._emission_policy.emit_image(
            context.experiment,
            f"{context.module_name}/cluster/heatmap/neuron_utilization",
            normalized_utilization_grid.unsqueeze(0),
            context.global_step,
            dataformats="CHW",
        )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__cleanup()

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: BaseException,
    ) -> None:
        self.__cleanup()

    def __release_forward(self, wrapper: _ForwardReplacement) -> None:
        wrapper.restore()
        if wrapper.cluster.__dict__.get(self._OWNER_ATTRIBUTE) is self:
            del wrapper.cluster.__dict__[self._OWNER_ATTRIBUTE]

    def __cleanup(self) -> None:
        for wrapper in reversed(self._forward_replacements):
            self.__release_forward(wrapper)
        self._forward_replacements.clear()
        self._clusters.clear()
        self._latest_observations.clear()
        self._latest_observation_steps.clear()
        self._survival_history.clear()
        self._previous_neuron_names.clear()
        self._pending_growth_events.clear()
        self._pending_pruning_events.clear()
        self._emission_policy.clear()
        self._last_emitted_step = 0
