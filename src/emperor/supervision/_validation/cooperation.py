"""Check route identities before binding supervision to sequence clusters."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor.supervision._context import SupervisionSite
from emperor.supervision._options import MaskingOptions, SupervisionOptions

if TYPE_CHECKING:
    from torch import nn

    from emperor.neuron import NeuronCluster
    from emperor.supervision._binding import Binding
    from emperor.supervision._config import SupervisionConfig, TemporalSupervisionConfig


class ClusterSupervisionValidationMixin:
    @classmethod
    def validate_clusters(cls, binding: Binding, modules: dict[str, nn.Module]) -> None:
        clusters = [
            (path, cast("NeuronCluster", module))
            for path, module in modules.items()
            if getattr(module, "supervision_cluster", False)
        ]
        cooperation = binding.cfg.option is SupervisionOptions.NEURON_COOPERATION
        if cooperation and (
            binding.site is not SupervisionSite.NEURON or len(clusters) != 1
        ):
            raise ValueError(
                f"{binding.identity} requires a Neuron site on a single learned sequence cluster."
            )

        for path, cluster in clusters:
            location = path or "<root>"
            inside = any(
                not path or name.startswith(path + ".") for name in binding.paths
            )
            if cluster.learning_config is not None:
                raise ValueError(
                    f"{binding.identity} cannot cross receiver-owned local learning at {location}."
                )
            if (
                cluster.growth_threshold is not None
                or cluster.pruning_threshold is not None
            ):
                raise ValueError(
                    f"{binding.identity} requires fixed Neuron membership at {location}."
                )
            if inside and cluster.beam_width > 1:
                raise ValueError(
                    f"{binding.identity} at {location} requires beam_width=1 for unambiguous visits."
                )
            if cooperation:
                cls.validate_cooperation(binding, path, cluster)
            if inside and binding.site is SupervisionSite.NEURON:
                cls.validate_visits(binding, path, cluster)

    @classmethod
    def validate_visits(
        cls, binding: Binding, path: str, cluster: NeuronCluster
    ) -> None:
        cfg = binding.cfg
        interval = cfg.interval or 1
        location = f"{binding.identity} at {path or '<root>'}"
        if binding.target_path is not None:
            raise ValueError(f"{location} must pair repeat visits to the same Neuron.")
        mode = getattr(cluster.sequence_routing_mode, "name", None)
        longest = 0
        if mode == "SEQUENTIAL":
            if binding.temporal:
                raise ValueError(
                    f"{location} needs repeat visits. Sequential routing visits each Neuron once."
                )
            # Fixed clusters are initialized in the same XYZ order as the sequential executor.
            prefix = path + "." if path else ""
            maximum = len(cluster.cluster)
            possible: range | list[int] = [
                i
                for i, name in enumerate(cluster.cluster, 1)
                if f"{prefix}cluster.{name}" in binding.paths and i % interval == 0
            ]
        elif mode == "LEARNED":
            shortest = 0
            if binding.temporal:
                temporal = cast("TemporalSupervisionConfig", cfg)
                horizons = temporal.prediction_horizons or (1,)
                weights = temporal.future_weights or (1.0,) * len(horizons)
                active = [
                    h for h, weight in zip(horizons, weights, strict=True) if weight > 0
                ]
                shortest, longest = min(active), max(active)
            # Entry counts as one visit. A single terminal candidate cannot
            # support a leave-one-out comparison, even if the entry has several.
            maximum = cluster.max_steps + 1
            if cfg.option is SupervisionOptions.NEURON_COOPERATION:
                terminal = cluster.neuron_config.terminal_config
                assert terminal is not None and terminal.sampler_config is not None
                if terminal.sampler_config.top_k == 1:
                    maximum = 1
            possible = range(interval, maximum + 1 - shortest, interval)
        else:
            raise ValueError(f"{location} needs sequence visits.")
        cls.validate_visit_schedule(cfg, possible, maximum, longest, location)

    @staticmethod
    def validate_visit_schedule(
        cfg: SupervisionConfig,
        possible: range | list[int],
        maximum: int,
        longest: int,
        location: str,
    ) -> None:
        if cfg.steps is not None:
            missing = [step for step in cfg.steps if step not in possible]
            if missing:
                raise ValueError(
                    f"{location} has no eligible visit for steps {missing}."
                )
            possible = sorted(cfg.steps)
        if not possible:
            raise ValueError(
                f"{location} has no eligible visit for the selected schedule and horizons."
            )
        earliest = possible[0]
        event_weights = cfg.event_weights
        if event_weights is not None:
            if possible[-1] > len(event_weights):
                raise ValueError(
                    f"{location} needs event weights through visit {possible[-1]}."
                )
            earliest = next((i for i in possible if event_weights[i - 1] > 0), 0)
            if not earliest:
                raise ValueError(
                    f"{location} needs positive weight at an eligible visit."
                )
        # A row may halt early, but each positive horizon must be attainable
        # on at least one configured source if the cluster runs to its limit.
        if earliest + longest > maximum:
            raise ValueError(
                f"{location} has no eligible source visit for horizon {longest}."
            )

    @staticmethod
    def validate_cooperation(
        binding: Binding, path: str, cluster: NeuronCluster
    ) -> None:
        location = path or "<root>"
        if (
            cluster.sequence_routing_mode is None
            or cluster.sequence_routing_mode.name != "LEARNED"
        ):
            raise ValueError(
                f"{binding.identity} requires learned sequence routing at {location}."
            )
        if binding.mask.option is not MaskingOptions.SPATIAL:
            raise ValueError(f"{binding.identity} requires the task's SPATIAL mask.")
        prefix = path + "." if path else ""
        if set(binding.paths) != {
            f"{prefix}cluster.{name}" for name in cluster.cluster
        }:
            raise ValueError(
                f"{binding.identity} must include the complete cluster at {location}."
            )
        if (cluster.entry_sampler_config.top_k or 0) < 2:
            raise ValueError(
                f"{binding.identity} requires entry top_k >= 2 at {location}."
            )
        if getattr(cluster.entry_sampler.router, "supervision_site", None) != "ROUTER":
            raise ValueError(
                f"{binding.identity} requires trainable entry gates at {location}."
            )
        for neuron in cluster.cluster.values():
            sampler = neuron.terminal.sampler
            if (
                getattr(getattr(sampler, "router", None), "supervision_site", None)
                != "ROUTER"
            ):
                raise ValueError(
                    f"{binding.identity} requires trainable terminal gates at {location}."
                )


class CooperationEventValidator:
    @staticmethod
    def validate_observations(targets: int, mixtures: int) -> None:
        if targets != 1 or not mixtures:
            raise ValueError(
                "Neuron cooperation requires one clean cluster target and live mixtures."
            )
