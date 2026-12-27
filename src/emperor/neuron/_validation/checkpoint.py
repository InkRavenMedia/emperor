from __future__ import annotations

from collections.abc import Mapping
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


class ClusterCheckpointValidator:
    @classmethod
    def validate_shapes(
        cls,
        owner: NeuronCluster,
        state: Mapping[str, object],
        prefix: str,
        neurons: Mapping[str, nn.Module],
    ) -> None:
        loader = "_load_from_state_dict"
        default_loader = getattr(nn.Module, loader)
        grid = owner.cluster
        pending: list[tuple[nn.Module, str]] = [(owner, prefix)]
        while pending:
            module, path = pending.pop()
            registered = cast("_LoadRegistrations", vars(module))
            hooks = registered["_load_state_dict_pre_hooks"]
            if len(hooks) > (1 if module is owner else 0):
                migration_id = getattr(module, "checkpoint_key_migration_id", None)
                if len(hooks) != 1 or migration_id not in hooks:
                    continue
            if (
                loader in registered
                or getattr(type(module), loader) is not default_loader
            ):
                continue
            if registered["_parameters"] or registered["_buffers"]:
                cls.validate_registered_tensors(registered, state, path)
            children = neurons if module is grid else registered["_modules"]
            pending.extend(
                (child, path + name + ".")
                for name, child in children.items()
                if child is not None
            )

    @staticmethod
    def validate_registered_tensors(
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
                if hasattr(incoming, "__torch_function__"):
                    continue
                raise RuntimeError(
                    f'While copying the parameter named "{key}", expected torch.Tensor '
                    f"or Tensor-like object from checkpoint but received {type(incoming)}"
                )
            if expected.ndim == 0 and incoming.shape == (1,):
                continue
            if incoming.shape != expected.shape:
                raise RuntimeError(
                    f"size mismatch for {key}: copying a param with shape "
                    f"{incoming.shape} from checkpoint, the shape in current model "
                    f"is {expected.shape}."
                )

    @staticmethod
    def validate_learning_identity(
        incoming: Tensor | None, expected_policy: Tensor | None
    ) -> None:
        if (incoming is None) != (expected_policy is None) or (
            incoming is not None
            and expected_policy is not None
            and not torch.equal(incoming.cpu(), expected_policy.cpu())
        ):
            raise RuntimeError(
                "Checkpoint does not match the cluster local learning policy."
            )

    @staticmethod
    def validate_topology(
        owner: NeuronCluster,
        topology: ClusterTopologyDelegate,
        incoming_neuron_names: tuple[str, ...],
    ) -> None:
        noncanonical_names = sorted(
            neuron_name
            for neuron_name in incoming_neuron_names
            if not topology.is_neuron_name(neuron_name)
            or neuron_name
            != topology.neuron_name(*topology.parse_neuron_name(neuron_name))
        )
        if noncanonical_names:
            raise RuntimeError(
                "NeuronCluster checkpoint topology contains non-canonical neuron "
                f"names: {noncanonical_names}."
            )

        invalid_names = sorted(
            neuron_name
            for neuron_name in incoming_neuron_names
            if not topology.is_within_grid_capacity(
                topology.parse_neuron_name(neuron_name)
            )
        )
        if invalid_names:
            raise RuntimeError(
                "NeuronCluster checkpoint topology contains neurons outside the "
                f"configured cluster capacity: {invalid_names}."
            )

        entry_neuron_names = {
            topology.neuron_name(*topology.coordinate_from_row(coordinate_row))
            for coordinate_row in cast(
                IndexRows[list[list[int]]],
                owner.entry_coordinates.detach().cpu(),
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

    @classmethod
    def validate_growth_counters(
        cls, owner: NeuronCluster, state: Mapping[str, Tensor], prefix: str
    ) -> None:
        for field in (
            "forwards_since_last_growth",
            "total_growth_count",
            "escape_counts",
        ):
            key = prefix + field
            expected: Tensor | None = getattr(owner, field)
            if expected is not None:
                cls.validate_counter(state.get(key), key, expected.shape)
            elif key in state:
                raise RuntimeError(f"Unexpected NeuronCluster growth counter {key}.")

    @staticmethod
    def validate_counter(value: object, key: str, shape: tuple[int, ...] = ()) -> None:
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

    @classmethod
    def validate_neuron_counters(cls, state: Mapping[str, Tensor], path: str) -> None:
        for field in ("batch_counter", "atrophy_counter"):
            key = path + field
            cls.validate_counter(state.get(key), key)

    @staticmethod
    def validate_inactive_maturity(
        state: Mapping[str, Tensor], path: str, name: str
    ) -> None:
        if (
            path + "routed_training_calls" in state
            or path + "growth_parent_coordinate" in state
        ):
            raise RuntimeError(f"Unexpected local maturity state for {name}.")

    @classmethod
    def validate_countdown(
        cls, countdown: Tensor | None, key: str, limit: int | None, name: str
    ) -> None:
        cls.validate_counter(countdown, key)
        if limit is None or int(cast(Tensor, countdown)) > limit:
            raise RuntimeError(f"Incompatible warmup countdown for {name}.")

    @staticmethod
    def validate_initial_neuron(name: str, in_initial_grid: bool) -> None:
        if not in_initial_grid:
            raise RuntimeError(f"Missing warmup countdown for {name}.")

    @staticmethod
    def validate_parent_coordinate(parent: object, name: str) -> None:
        if (
            not isinstance(parent, Tensor)
            or parent.shape != (3,)
            or parent.dtype != torch.int64
        ):
            raise RuntimeError(
                f"NeuronCluster checkpoint has an invalid growth parent for {name}."
            )

    @staticmethod
    def validate_growth_parent(
        topology: ClusterTopologyDelegate,
        coordinate: tuple[int, int, int],
        parent_name: str,
        name: str,
        names: tuple[str, ...],
        remaining: int,
    ) -> None:
        if (
            parent_name == name
            or not topology.is_within_grid_capacity(coordinate)
            or (remaining > 1 and parent_name not in names)
        ):
            raise RuntimeError(
                f"NeuronCluster checkpoint has an invalid growth parent for {name}."
            )

    @staticmethod
    def validate_absent_countdown(
        state: Mapping[str, Tensor], warmup: str, name: str
    ) -> None:
        if warmup in state:
            raise RuntimeError(f"Unexpected warmup countdown for {name}.")

    @staticmethod
    def validate_halting_owner(
        owner: NeuronCluster,
        incoming_neuron_names: Mapping[str, None],
        route_predictors: set[str],
    ) -> None:
        winner_owned = (
            getattr(owner, "halting_owner", None)
            is NeuronHaltingOwnerOptions.WINNING_NEURON
        )
        expected: set[str] = set(incoming_neuron_names) if winner_owned else set()
        if route_predictors != expected:
            raise RuntimeError("Checkpoint does not match the cluster halting owner.")
