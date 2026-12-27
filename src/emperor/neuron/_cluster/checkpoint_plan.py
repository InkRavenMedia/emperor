from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor.neuron._cluster.routing.state import IndexRows
from emperor.neuron._validation.checkpoint import ClusterCheckpointValidator

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate


@dataclass(frozen=True)
class CheckpointPlan:
    names: tuple[str, ...]
    parents: frozenset[str]
    countdowns: dict[str, Tensor]


class CheckpointPlanner:
    VALIDATOR = ClusterCheckpointValidator

    def __init__(self, owner: NeuronCluster, topology: ClusterTopologyDelegate) -> None:
        self.__owner = owner
        self.__topology = topology

    def prepare(
        self, state: Mapping[str, Tensor], prefix: str
    ) -> CheckpointPlan | None:
        incoming = state.get(prefix + "learning_identity")
        expected_policy = getattr(self.__owner, "learning_identity", None)
        self.VALIDATOR.validate_learning_identity(incoming, expected_policy)
        cluster = f"{prefix}cluster."
        names = self.__incoming_neuron_names(state, cluster)
        if not names:
            return None
        self.VALIDATOR.validate_topology(self.__owner, self.__topology, names)
        self.VALIDATOR.validate_growth_counters(self.__owner, state, prefix)

        parents: set[str] = set()
        countdowns: dict[str, Tensor] = {}
        for name in names:
            path = f"{cluster}{name}."
            self.VALIDATOR.validate_neuron_counters(state, path)
            warmup_key = path + "warmup_remaining_steps"
            if self.__owner.growth_local_maturity_flag:
                self.__plan_maturity(state, path, name, names, parents, countdowns)
                continue
            self.VALIDATOR.validate_inactive_maturity(state, path, name)
            if warmup_key in state:
                countdown = state.get(warmup_key)
                self.VALIDATOR.validate_countdown(
                    countdown, warmup_key, self.__owner.growth_warmup_steps, name
                )
                countdowns[name] = cast(Tensor, countdown)
            elif self.__owner.growth_warmup_steps is not None:
                self.VALIDATOR.validate_initial_neuron(
                    name, self.__is_in_initial_grid(name)
                )
        return CheckpointPlan(names, frozenset(parents), countdowns)

    def validate_shapes(
        self,
        state: Mapping[str, object],
        prefix: str,
        neurons: Mapping[str, nn.Module],
    ) -> None:
        self.VALIDATOR.validate_shapes(self.__owner, state, prefix, neurons)

    def __plan_maturity(
        self,
        state: Mapping[str, Tensor],
        path: str,
        name: str,
        names: tuple[str, ...],
        parents: set[str],
        countdowns: dict[str, Tensor],
    ) -> None:
        age_key = path + "routed_training_calls"
        age = state.get(age_key)
        self.VALIDATOR.validate_counter(age, age_key)
        age = cast(Tensor, age)
        parent = state.get(path + "growth_parent_coordinate")
        warmup = path + "warmup_remaining_steps"
        if parent is None and warmup not in state and self.__is_in_initial_grid(name):
            return
        self.VALIDATOR.validate_parent_coordinate(parent, name)
        coordinate = self.__topology.coordinate_from_row(
            cast(IndexRows[list[int]], parent).tolist()
        )
        parent_name = self.__topology.neuron_name(*coordinate)
        duration = self.__owner.growth_warmup_steps
        remaining = max((duration or 0) - int(age), 0)
        self.VALIDATOR.validate_growth_parent(
            self.__topology, coordinate, parent_name, name, names, remaining
        )
        parents.add(name)
        if duration is not None:
            self.VALIDATOR.validate_counter(state.get(warmup), warmup)
            countdowns[name] = age.new_full((), remaining)
        else:
            self.VALIDATOR.validate_absent_countdown(state, warmup, name)

    def __incoming_neuron_names(
        self,
        state_dict: Mapping[str, Tensor],
        cluster_prefix: str,
    ) -> tuple[str, ...]:
        incoming_neuron_names: dict[str, None] = {}
        route_predictors: set[str] = set()
        for state_key in state_dict:
            if not state_key.startswith(cluster_prefix):
                continue
            neuron_name, _, field = state_key[len(cluster_prefix) :].partition(".")
            if field.startswith("route_halting_model."):
                route_predictors.add(neuron_name)
            if neuron_name.startswith("neuron") or field in (
                "batch_counter",
                "atrophy_counter",
            ):
                incoming_neuron_names.setdefault(neuron_name, None)
        # Reject incompatible ownership before rebuilding the live grid.
        self.VALIDATOR.validate_halting_owner(
            self.__owner, incoming_neuron_names, route_predictors
        )
        return tuple(incoming_neuron_names)

    def __is_in_initial_grid(self, neuron_name: str) -> bool:
        x, y, z = self.__topology.parse_neuron_name(neuron_name)
        owner = self.__owner
        return (
            owner.initial_x_axis_start
            <= x
            < owner.initial_x_axis_start + owner.initial_x_axis_total_neurons
            and owner.initial_y_axis_start
            <= y
            < owner.initial_y_axis_start + owner.initial_y_axis_total_neurons
            and owner.initial_z_axis_start
            <= z
            < owner.initial_z_axis_start + owner.initial_z_axis_total_neurons
        )
