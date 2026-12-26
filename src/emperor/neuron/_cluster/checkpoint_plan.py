from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, TypedDict, cast

import torch
from torch import Tensor, nn

from emperor.neuron._cluster.routing.state import IndexRows
from emperor.neuron._options import NeuronHaltingOwnerOptions

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate

    class _LoadRegistrations(TypedDict):
        _parameters: Mapping[str, Tensor | None]
        _buffers: Mapping[str, Tensor | None]
        _non_persistent_buffers_set: set[str]
        _modules: Mapping[str, nn.Module | None]
        _load_state_dict_pre_hooks: Mapping[int, object]


@dataclass(frozen=True)
class CheckpointPlan:
    names: tuple[str, ...]
    parents: frozenset[str]
    countdowns: dict[str, Tensor]


class CheckpointPlanner:
    def __init__(self, owner: NeuronCluster, topology: ClusterTopologyDelegate) -> None:
        self.__owner = owner
        self.__topology = topology

    def prepare(
        self, state: Mapping[str, Tensor], prefix: str
    ) -> CheckpointPlan | None:
        incoming = state.get(prefix + "learning_identity")
        expected_policy = getattr(self.__owner, "learning_identity", None)
        if (incoming is None) != (expected_policy is None) or (
            incoming is not None
            and expected_policy is not None
            and not torch.equal(incoming.cpu(), expected_policy.cpu())
        ):
            raise RuntimeError(
                "Checkpoint does not match the cluster local learning policy."
            )
        cluster = f"{prefix}cluster."
        names = self.__incoming_neuron_names(state, cluster)
        if not names:
            return None
        self.__validate_topology(names)
        for field in (
            "forwards_since_last_growth",
            "total_growth_count",
            "escape_counts",
        ):
            key = prefix + field
            expected: Tensor | None = getattr(self.__owner, field)
            if expected is not None:
                self.__counter(state, key, expected.shape)
            elif key in state:
                raise RuntimeError(f"Unexpected NeuronCluster growth counter {key}.")

        parents: set[str] = set()
        countdowns: dict[str, Tensor] = {}
        for name in names:
            path = f"{cluster}{name}."
            self.__counter(state, path + "batch_counter")
            self.__counter(state, path + "atrophy_counter")
            warmup_key = path + "warmup_remaining_steps"
            if self.__owner.growth_local_maturity_flag:
                self.__plan_maturity(state, path, name, names, parents, countdowns)
            elif (
                path + "routed_training_calls" in state
                or path + "growth_parent_coordinate" in state
            ):
                raise RuntimeError(f"Unexpected local maturity state for {name}.")
            elif warmup_key in state:
                countdown = self.__counter(state, warmup_key)
                limit = self.__owner.growth_warmup_steps
                if limit is None or int(countdown) > limit:
                    raise RuntimeError(f"Incompatible warmup countdown for {name}.")
                countdowns[name] = countdown
            elif (
                self.__owner.growth_warmup_steps is not None
                and not self.__is_in_initial_grid(name)
            ):
                raise RuntimeError(f"Missing warmup countdown for {name}.")
        return CheckpointPlan(names, frozenset(parents), countdowns)

    def validate_shapes(
        self,
        state: Mapping[str, object],
        prefix: str,
        neurons: Mapping[str, nn.Module],
    ) -> None:
        # Inspect registrations directly. Calling state_dict() would invoke
        # save hooks, including those of an unfinished per-visit optimizer.
        loader = "_load_from_state_dict"
        default_loader = getattr(nn.Module, loader)
        grid = self.__owner.cluster
        pending: list[tuple[nn.Module, str]] = [(self.__owner, prefix)]
        while pending:
            module, path = pending.pop()
            registered = cast("_LoadRegistrations", vars(module))
            # A key-only migration leaves values at registered paths intact.
            # Any additional pre-hook may reshape its own state or a descendant's.
            hooks = registered["_load_state_dict_pre_hooks"]
            if len(hooks) > (1 if module is self.__owner else 0):
                migration_id = getattr(module, "checkpoint_key_migration_id", None)
                if len(hooks) != 1 or migration_id not in hooks:
                    continue
            if (
                loader in registered
                or getattr(type(module), loader) is not default_loader
            ):
                continue
            if registered["_parameters"] or registered["_buffers"]:
                self.__validate_registered_tensors(registered, state, path)
            children = neurons if module is grid else registered["_modules"]
            pending.extend(
                (child, path + name + ".")
                for name, child in children.items()
                if child is not None
            )

    @staticmethod
    def __validate_registered_tensors(
        registered: _LoadRegistrations, state: Mapping[str, object], path: str
    ) -> None:
        for name, expected in chain(
            registered["_parameters"].items(), registered["_buffers"].items()
        ):
            if expected is None or name in registered["_non_persistent_buffers_set"]:
                continue
            key = path + name
            if key not in state or nn.parameter.is_lazy(expected):
                continue
            incoming = state[key]
            if not isinstance(incoming, Tensor):
                # PyTorch accepts tensor-like objects using __torch_function__.
                if hasattr(incoming, "__torch_function__"):
                    continue
                raise RuntimeError(
                    f'While copying the parameter named "{key}", expected torch.Tensor '
                    f"or Tensor-like object from checkpoint but received {type(incoming)}"
                )
            # PyTorch accepts legacy one-element vectors for scalars.
            if expected.ndim == 0 and incoming.shape == (1,):
                continue
            if incoming.shape != expected.shape:
                raise RuntimeError(
                    f"size mismatch for {key}: copying a param with shape "
                    f"{incoming.shape} from checkpoint, the shape in current model "
                    f"is {expected.shape}."
                )

    @staticmethod
    def __counter(
        state: Mapping[str, Tensor], key: str, shape: tuple[int, ...] = ()
    ) -> Tensor:
        value = state.get(key)
        if (
            not isinstance(value, Tensor)
            or value.shape != shape
            or value.dtype != torch.int64
            or (value < 0).any()
        ):
            label = (
                "invalid routed training age"
                if key.endswith("routed_training_calls")
                else "missing or invalid counter"
            )
            raise RuntimeError(f"NeuronCluster checkpoint has {label} for {key}.")
        return value

    def __plan_maturity(
        self,
        state: Mapping[str, Tensor],
        path: str,
        name: str,
        names: tuple[str, ...],
        parents: set[str],
        countdowns: dict[str, Tensor],
    ) -> None:
        age = self.__counter(state, path + "routed_training_calls")
        parent = state.get(path + "growth_parent_coordinate")
        warmup = path + "warmup_remaining_steps"
        if parent is None and warmup not in state and self.__is_in_initial_grid(name):
            return
        if (
            not isinstance(parent, Tensor)
            or parent.shape != (3,)
            or parent.dtype != torch.int64
        ):
            raise RuntimeError(
                f"NeuronCluster checkpoint has an invalid growth parent for {name}."
            )
        coordinate = self.__topology.coordinate_from_row(
            cast(IndexRows[list[int]], parent).tolist()
        )
        parent_name = self.__topology.neuron_name(*coordinate)
        duration = self.__owner.growth_warmup_steps
        remaining = max((duration or 0) - int(age), 0)
        if (
            parent_name == name
            or not self.__topology.is_within_grid_capacity(coordinate)
            or (remaining > 1 and parent_name not in names)
        ):
            raise RuntimeError(
                f"NeuronCluster checkpoint has an invalid growth parent for {name}."
            )
        parents.add(name)
        if duration is not None:
            self.__counter(state, warmup)
            countdowns[name] = age.new_full((), remaining)
        elif warmup in state:
            raise RuntimeError(f"Unexpected warmup countdown for {name}.")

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
        winner_owned = (
            getattr(self.__owner, "halting_owner", None)
            is NeuronHaltingOwnerOptions.WINNING_NEURON
        )
        expected: set[str] = set(incoming_neuron_names) if winner_owned else set()
        if route_predictors != expected:
            raise RuntimeError("Checkpoint does not match the cluster halting owner.")
        return tuple(incoming_neuron_names)

    def __validate_topology(
        self,
        incoming_neuron_names: tuple[str, ...],
    ) -> None:
        noncanonical_names = sorted(
            neuron_name
            for neuron_name in incoming_neuron_names
            if not self.__topology.is_neuron_name(neuron_name)
            or neuron_name
            != self.__topology.neuron_name(
                *self.__topology.parse_neuron_name(neuron_name)
            )
        )
        if noncanonical_names:
            raise RuntimeError(
                "NeuronCluster checkpoint topology contains non-canonical neuron "
                f"names: {noncanonical_names}."
            )

        invalid_names = sorted(
            neuron_name
            for neuron_name in incoming_neuron_names
            if not self.__topology.is_within_grid_capacity(
                self.__topology.parse_neuron_name(neuron_name)
            )
        )
        if invalid_names:
            raise RuntimeError(
                "NeuronCluster checkpoint topology contains neurons outside the "
                f"configured cluster capacity: {invalid_names}."
            )

        entry_neuron_names = {
            self.__topology.neuron_name(
                *self.__topology.coordinate_from_row(coordinate_row)
            )
            for coordinate_row in cast(
                IndexRows[list[list[int]]],
                self.__owner.entry_coordinates.detach().cpu(),
            ).tolist()
        }
        missing_entry_neuron_names = sorted(
            entry_neuron_names - set(incoming_neuron_names)
        )
        if missing_entry_neuron_names:
            raise RuntimeError(
                "NeuronCluster checkpoint topology is missing configured "
                f"entry-plane neurons: {missing_entry_neuron_names}."
            )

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
