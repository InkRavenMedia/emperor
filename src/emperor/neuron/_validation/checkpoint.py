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
    from emperor.neuron._config import (
        NeuronEvolutionStage,
        NeuronRegionConfig,
        NucleusConfig,
    )

    class _LoadRegistrations(TypedDict):
        _parameters: Mapping[str, Tensor | None]
        _buffers: Mapping[str, Tensor | None]
        _non_persistent_buffers_set: set[str]
        _modules: Mapping[str, nn.Module | None]
        _load_state_dict_pre_hooks: Mapping[int, object]


class ClusterCheckpointValidator:
    @staticmethod
    def validate_processor_boundary(owner: NeuronCluster) -> None:
        from emperor.sampler import RoutingBatch

        if owner.boundary.busy or RoutingBatch.in_backward():
            raise RuntimeError(
                "Finish forward and backward before restoring neuron processors."
            )

    @classmethod
    def validate_shapes(
        cls,
        owner: NeuronCluster,
        state: Mapping[str, object],
        prefix: str,
        neurons: Mapping[str, nn.Module],
        *,
        complete: bool = False,
    ) -> None:
        loader = "_load_from_state_dict"
        default_loader = getattr(nn.Module, loader)
        grid = owner.cluster
        expected: set[str] = set()
        delegated: list[str] = []
        pending: list[tuple[nn.Module, str]] = [(owner, prefix)]
        while pending:
            module, path = pending.pop()
            registered = cast("_LoadRegistrations", vars(module))
            hooks = registered["_load_state_dict_pre_hooks"]
            if len(hooks) > (1 if module is owner else 0):
                migration_id = getattr(module, "checkpoint_key_migration_id", None)
                if migration_id is None and complete:
                    migration_id = getattr(module, "checkpoint_preparation_id", None)
                if len(hooks) != 1 or migration_id not in hooks:
                    delegated.append(path)
                    continue
            if (
                loader in registered
                or getattr(type(module), loader) is not default_loader
            ):
                delegated.append(path)
                continue
            if registered["_parameters"] or registered["_buffers"]:
                cls.validate_registered_tensors(registered, state, path)
                if complete:
                    expected.update(
                        path + key
                        for key, tensor in chain(
                            registered["_parameters"].items(),
                            registered["_buffers"].items(),
                        )
                        if tensor is not None
                        and key not in registered["_non_persistent_buffers_set"]
                    )
            children = neurons if module is grid else registered["_modules"]
            pending.extend(
                (child, path + name + ".")
                for name, child in children.items()
                if child is not None
            )
        if complete:
            missing = expected.difference(state)
            if missing:
                raise RuntimeError(
                    f"Missing key(s) in processor checkpoint: {sorted(missing)}"
                )
            # Custom loaders own their key schema, including any migrations.
            skipped = tuple(delegated)
            unexpected = sorted(
                key
                for key in state
                if key.startswith(prefix)
                and key not in expected
                and not key.startswith(skipped)
            )
            if unexpected:
                raise RuntimeError(
                    f"Unexpected key(s) in processor checkpoint: {unexpected}"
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
            if (
                incoming.is_meta
                or incoming.layout != expected.layout
                or incoming.is_quantized != expected.is_quantized
            ):
                raise RuntimeError(f"Cannot copy checkpoint tensor layout for {key}.")
            if expected.ndim == 0 and incoming.shape == (1,):
                continue
            if incoming.shape != expected.shape:
                raise RuntimeError(
                    f"size mismatch for {key}: copying a param with shape "
                    f"{incoming.shape} from checkpoint, the shape in current model "
                    f"is {expected.shape}."
                )

    @staticmethod
    def validate_region_identity(
        incoming: Tensor | None, expected: Tensor | None
    ) -> None:
        if incoming is None and expected is None:
            return
        if (
            expected is None
            or not isinstance(incoming, Tensor)
            or incoming.dtype != expected.dtype
            or not torch.equal(incoming.cpu(), expected.cpu())
        ):
            raise RuntimeError("Checkpoint does not match the cluster nucleus regions.")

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

    @classmethod
    def validate_usage_progress(
        cls, state: Mapping[str, Tensor], path: str, freezing: bool
    ) -> None:
        key = path + "processed_batches"
        cls.validate_counter(state.get(key), key)
        if freezing:
            resumed = state.get(path + "updates_resumed")
            if (
                not isinstance(resumed, Tensor)
                or resumed.shape != ()
                or resumed.dtype != torch.bool
            ):
                raise RuntimeError(f"Missing or invalid updates_resumed for {path}")

    @staticmethod
    def validate_student_progress(
        state: Mapping[str, Tensor],
        path: str,
        threshold: int,
        prepared: bool,
        attached: bool,
    ) -> None:
        key = path + "processed_batches"
        if prepared and int(state[key]) < threshold:
            raise RuntimeError(
                f"Checkpoint student below the eligibility threshold at {path}"
            )
        if attached and not prepared:
            raise RuntimeError(
                f"Load a checkpoint without a student into a fresh site at {path}"
            )

    @staticmethod
    def validate_student_weights(
        state: Mapping[str, object], path: str, student: nn.Module
    ) -> None:
        for name, parameter in student.named_parameters():
            key = path + "student." + name
            incoming = state.get(key)
            if not isinstance(incoming, Tensor) or incoming.shape != parameter.shape:
                raise RuntimeError(f"Missing or incompatible student parameter {key}.")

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

    @classmethod
    def validate_evolution_progress(
        cls,
        state: Mapping[str, Tensor],
        path: str,
        stages: tuple[NeuronEvolutionStage, ...],
        region: NeuronRegionConfig | None,
        prepared: bool,
    ) -> None:
        explicit = bool(region and region.evolution_stages)
        key = path + "evolution_stage"
        if explicit or key in state:
            cls.validate_counter(state.get(key), key)
        index = int(state[key]) if key in state else 0
        identity = state.get(path + "active_identity")
        if identity is not None and (
            not isinstance(cast(object, identity), Tensor)
            or identity.dtype != torch.uint8
            or identity.shape != (32,)
        ):
            raise RuntimeError(f"Invalid active nucleus identity at {path}")
        if index > len(stages) or (stages and bool(index) != (identity is not None)):
            raise RuntimeError(
                f"Invalid evolution stage or missing active nucleus identity at {path}"
            )
        if (
            index
            and int(state[path + "processed_batches"]) < stages[index - 1].after_batches
        ):
            raise RuntimeError(
                f"Promoted nucleus below the eligibility threshold at {path}"
            )
        if prepared and stages and index >= len(stages):
            raise RuntimeError(f"Student beyond the last evolution stage at {path}")
        if explicit:
            for field in (
                "imitation_steps",
                "introduced_experts",
                "student_experts",
                "introduction_progress",
            ):
                cls.validate_counter(state.get(path + field), path + field)
            if not prepared and (
                int(state[path + "imitation_steps"])
                or int(state[path + "student_experts"])
            ):
                raise RuntimeError(f"Missing prepared student at {path}")
            length = stages[index - 1].introduction_batches if index else 0
            progress = int(state[path + "introduction_progress"])
            available = (
                int(state[path + "processed_batches"]) - stages[index - 1].after_batches
                if index
                else 0
            )
            if progress > min(available, max(0, length - 1)):
                raise RuntimeError(f"Invalid introduction progress at {path}")
            assert region is not None
            cls.validate_prior_experts(
                region, stages, index - 1, int(state[path + "introduced_experts"])
            )
            cls.validate_prior_experts(
                region,
                stages,
                index if prepared else -1,
                int(state[path + "student_experts"]),
            )

    @staticmethod
    def validate_prior_experts(
        region: NeuronRegionConfig,
        stages: tuple[NeuronEvolutionStage, ...],
        transition: int,
        count: int,
    ) -> None:
        if transition < 0 or stages[transition].initialization == "fresh":
            if count != 0:
                raise RuntimeError("Unexpected prior expert count without expansion.")
            return
        from emperor.experts import SoftExpertExpansion

        source = (
            region.nucleus_config
            if transition == 0
            else stages[transition - 1].nucleus_config
        )
        if SoftExpertExpansion.configured_counts(source) != {count} or count < 1:
            raise RuntimeError(
                "Checkpoint prior expert count differs from the expansion source."
            )

    @staticmethod
    def validate_active_target(
        config: NucleusConfig | None, digest: bytes, path: str
    ) -> None:
        from emperor.neuron._config import NeuronClusterConfig

        if (
            config is None
            or NeuronClusterConfig.architecture_identity(config) != digest
        ):
            raise RuntimeError(
                f"Unknown active nucleus at {path} Register the exact trusted template using register_replacement before loading."
            )

    @staticmethod
    def validate_active_weights(
        state: Mapping[str, object], path: str, nucleus: nn.Module
    ) -> None:
        for name, parameter in nucleus.named_parameters():
            key = path + "nucleus." + name
            received = state.get(key)
            if not isinstance(received, Tensor) or received.shape != parameter.shape:
                raise RuntimeError(f"Missing or incompatible active parameter {key}.")
