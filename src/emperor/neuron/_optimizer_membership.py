"""Resolve Neuron optimizer ownership from registered roles and identities."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NotRequired, TypeAlias, TypedDict, cast

from torch import nn
from torch.optim import Optimizer

from emperor.neuron._optimizer_state import OptimizerStateSchema
from emperor.neuron._update import VisitOptimizer

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster


class _ParameterGroup(TypedDict):
    params: list[nn.Parameter]
    param_names: NotRequired[object]


_ParameterLocations: TypeAlias = dict[int, list[tuple[Optimizer, _ParameterGroup]]]
_ClusterSignature: TypeAlias = tuple[tuple[str, int, bool], ...]


@dataclass(frozen=True)
class OptimizerMembership:
    """Last successful synchronization. No tensor or retired module is retained."""

    neuron_names: dict[int, set[str]]
    parameter_ids: dict[int, set[int]]
    signatures: dict[int, _ClusterSignature]
    names_by_id: dict[int, str]
    ids_by_name: dict[str, int]
    post_wrap_parameter_ids: set[int]

    @classmethod
    def empty(cls) -> OptimizerMembership:
        return cls({}, {}, {}, {}, {}, set())

    @staticmethod
    def cluster_signature(cluster: NeuronCluster) -> _ClusterSignature:
        return tuple(
            (name, id(parameter), parameter.requires_grad)
            for name, parameter in cluster.named_parameters(remove_duplicate=False)
        )

    def has_changed(self, clusters: Sequence[NeuronCluster]) -> bool:
        return any(
            self.neuron_names.get(id(cluster)) != set(cluster.cluster.keys())
            or self.signatures.get(id(cluster)) != self.cluster_signature(cluster)
            for cluster in clusters
        )


@dataclass(frozen=True)
class MembershipSnapshot:
    """Preserve both the previous assignment and pending checkpoint removals."""

    previous: OptimizerMembership
    removed_ids: tuple[tuple[NeuronCluster, set[int]], ...]

    @classmethod
    def capture(
        cls, previous: OptimizerMembership, clusters: Sequence[NeuronCluster]
    ) -> MembershipSnapshot:
        removed = tuple(
            (cluster, set(cluster.checkpoint_removed_parameter_ids))
            for cluster in clusters
        )
        return cls(previous, removed)

    def restore(self) -> OptimizerMembership:
        for cluster, removed in self.removed_ids:
            cluster.checkpoint_removed_parameter_ids.update(removed)
        return self.previous


@dataclass(frozen=True)
class _RetainedGroup:
    group: _ParameterGroup
    parameters: list[nn.Parameter]
    names: list[str] | None


@dataclass(frozen=True)
class OptimizerGroupChange:
    """Group edits that can be inspected before any scheduler or optimizer changes."""

    optimizer: Optimizer
    groups: tuple[_RetainedGroup, ...]
    stale_ids: set[int]
    removed_indices: tuple[int, ...]

    def apply(self) -> None:
        for retained in self.groups:
            retained.group["params"] = retained.parameters
            if retained.names is not None:
                retained.group["param_names"] = retained.names
        for parameter in list(self.optimizer.state):
            if id(parameter) in self.stale_ids:
                self.optimizer.state.pop(parameter)
        removed = set(self.removed_indices)
        self.optimizer.param_groups[:] = [
            group
            for index, group in enumerate(self.optimizer.param_groups)
            if index not in removed
        ]


class OptimizerMembershipChange:
    """Plan removals and replacements, then assign new roles to surviving groups."""

    def __init__(
        self,
        previous: OptimizerMembership,
        module: nn.Module,
        clusters: Sequence[NeuronCluster],
        optimizers: Sequence[Optimizer],
        registered_ids: set[int] | None,
    ) -> None:
        self.previous = previous
        self.clusters = clusters
        self.optimizers = optimizers
        self.registered_ids = registered_ids
        self.private_ids = VisitOptimizer.private_ids(module)
        if self.private_ids.intersection(self.__parameter_locations()):
            raise RuntimeError(
                "The outer optimizer contains private Neuron parameters."
            )
        self.parameters_by_name = dict(module.named_parameters(remove_duplicate=False))
        self.names_by_id: dict[int, str] = {}
        for name, parameter in self.parameters_by_name.items():
            self.names_by_id.setdefault(id(parameter), name)
        self.cluster_parameters = {
            id(cluster): tuple(cluster.parameters()) for cluster in clusters
        }
        self.parameter_ids = {
            cluster_id: {id(parameter) for parameter in parameters}
            for cluster_id, parameters in self.cluster_parameters.items()
        }
        self.neuron_names = {
            id(cluster): set(cluster.cluster.keys()) for cluster in clusters
        }
        self.live_ids = {
            parameter_id for ids in self.parameter_ids.values() for parameter_id in ids
        }
        self.replacements = self.__same_name_replacements()

    def plan_group_changes(self) -> list[OptimizerGroupChange]:
        removed_ids: set[int] = set()
        topology_pruned = False
        for cluster in self.clusters:
            key = id(cluster)
            removed_ids.update(
                self.previous.parameter_ids.get(key, set()) - self.parameter_ids[key]
            )
            removed_ids.update(cluster.checkpoint_removed_parameter_ids)
            if self.previous.neuron_names.get(key, set()) - self.neuron_names[key]:
                topology_pruned = True
        if not (removed_ids or topology_pruned or self.replacements):
            return []

        # A pruned parameter may still be shared with another live module.
        stale_ids = removed_ids.difference(self.names_by_id)
        changes: list[OptimizerGroupChange] = []
        for optimizer in self.optimizers:
            groups = tuple(
                self.__retain_group(group, stale_ids)
                for group in self.__groups(optimizer)
            )
            removed_indices = tuple(
                index
                for index, retained in enumerate(groups)
                if retained.group["params"] and not retained.parameters
            )
            changes.append(
                OptimizerGroupChange(optimizer, groups, stale_ids, removed_indices)
            )
        return changes

    def assign_new_parameters(self) -> OptimizerMembership:
        locations = self.__parameter_locations()
        for cluster in self.clusters:
            self.__add_cluster_parameters(cluster, locations)
        self.__warn_about_unoptimized_parameters(locations)

        post_wrap_ids: set[int] = (
            set()
            if self.registered_ids is None
            else self.live_ids - self.registered_ids
        )
        membership = OptimizerMembership(
            neuron_names=self.neuron_names,
            parameter_ids=self.parameter_ids,
            signatures={
                id(cluster): OptimizerMembership.cluster_signature(cluster)
                for cluster in self.clusters
            },
            names_by_id=self.names_by_id,
            ids_by_name={
                name: id(parameter)
                for name, parameter in self.parameters_by_name.items()
            },
            post_wrap_parameter_ids=post_wrap_ids,
        )
        for cluster in self.clusters:
            cluster.checkpoint_removed_parameter_ids.clear()
        return membership

    @staticmethod
    def __groups(optimizer: Optimizer) -> list[_ParameterGroup]:
        # Optimizer owns the parameter lists. Optional labels require validation
        # because applications may supply their own names instead of module paths.
        return cast(list[_ParameterGroup], optimizer.param_groups)

    def __parameter_locations(self) -> _ParameterLocations:
        locations: _ParameterLocations = {}
        for optimizer in self.optimizers:
            for group in self.__groups(optimizer):
                for parameter in group["params"]:
                    locations.setdefault(id(parameter), []).append((optimizer, group))
        return locations

    def __same_name_replacements(self) -> dict[int, list[nn.Parameter]]:
        locations = self.__parameter_locations()
        previous_ids = {
            parameter_id
            for ids in self.previous.parameter_ids.values()
            for parameter_id in ids
        }
        candidates: dict[int, set[int]] = {}
        live_parameters = {
            id(parameter): parameter for parameter in self.parameters_by_name.values()
        }
        for name, parameter in self.parameters_by_name.items():
            old_id = self.previous.ids_by_name.get(name)
            if (
                old_id is None
                or old_id not in previous_ids
                or id(parameter) in self.private_ids
            ):
                continue
            if id(parameter) in self.live_ids and id(parameter) not in locations:
                candidates.setdefault(id(parameter), set()).add(old_id)

        replacement_owners: dict[int, int] = {}
        optimizer_order = {
            parameter_id: index for index, parameter_id in enumerate(locations)
        }
        for parameter_id, aliases in candidates.items():
            owners = {
                (id(optimizer), id(group))
                for old_id in aliases
                for optimizer, group in locations.get(old_id, [])
            }
            if len(owners) > 1:
                raise RuntimeError(
                    "Cannot synchronize a Neuron parameter replacement with ambiguous "
                    "optimizer group ownership across its previous aliases."
                )
            if not owners:
                continue
            old_id = min(
                aliases.intersection(locations), key=optimizer_order.__getitem__
            )
            # A split can leave one of the original shared roles in use.
            if old_id in live_parameters:
                replacement_owners[old_id] = old_id
            replacement_owners[parameter_id] = old_id

        # Walk live roles once so each split keeps module registration order.
        replacements: dict[int, list[nn.Parameter]] = {}
        for parameter_id, parameter in live_parameters.items():
            owner = replacement_owners.get(parameter_id)
            if owner is not None:
                replacements.setdefault(owner, []).append(parameter)
        return replacements

    def __retain_group(
        self, group: _ParameterGroup, stale_ids: set[int]
    ) -> _RetainedGroup:
        labels = group.get("param_names")
        parameters = group["params"]
        if labels is not None and (
            not OptimizerStateSchema.is_name_list(labels)
            or len(labels) != len(parameters)
        ):
            raise RuntimeError(
                "Cannot safely prune Neuron optimizer parameters because "
                "param_names are not aligned with params."
            )
        canonical = labels is not None and all(
            self.previous.names_by_id.get(
                id(parameter), self.names_by_id.get(id(parameter))
            )
            == label
            for parameter, label in zip(parameters, labels, strict=True)
        )
        retained: list[nn.Parameter] = []
        retained_names: list[str] | None = [] if labels is not None else None
        for index, parameter in enumerate(parameters):
            replacements = self.replacements.get(id(parameter))
            if replacements is None:
                if id(parameter) in stale_ids:
                    continue
                replacements = [parameter]
            retained.extend(replacements)
            if labels is None or retained_names is None:
                continue
            if len(replacements) > 1 and not canonical:
                raise RuntimeError(
                    "Cannot derive names for split Neuron optimizer parameters "
                    "because the owning group does not use fully-qualified module names."
                )
            label = labels[index]
            retained_names.extend(
                self.names_by_id.get(id(replacement), label) if canonical else label
                for replacement in replacements
            )
        return _RetainedGroup(group, retained, retained_names)

    def __add_cluster_parameters(
        self, cluster: NeuronCluster, locations: _ParameterLocations
    ) -> None:
        named_parameters = list(cluster.named_parameters(remove_duplicate=False))
        cluster_order: dict[int, int] = {}
        parameters_by_role: dict[str, list[nn.Parameter]] = {}
        for index, (name, parameter) in enumerate(named_parameters):
            cluster_order.setdefault(id(parameter), index)
            role = self.__neuron_role(name)
            if role is not None:
                parameters_by_role.setdefault(role, []).append(parameter)

        for name, parameter in named_parameters:
            if id(parameter) in locations or id(parameter) in self.private_ids:
                continue
            role = self.__neuron_role(name)
            if role is None:
                continue
            owners = {
                (id(optimizer), id(group)): (optimizer, group)
                for exemplar in parameters_by_role[role]
                for optimizer, group in locations.get(id(exemplar), [])
            }
            if len(owners) != 1:
                continue
            owner, group = next(iter(owners.values()))
            self.__insert_in_cluster_order(group, parameter, cluster_order)
            locations[id(parameter)] = [(owner, group)]

    @staticmethod
    def __neuron_role(name: str) -> str | None:
        parts = name.split(".", 2)
        if (
            len(parts) != 3
            or parts[0] != "cluster"
            or not parts[1].startswith("neuron_")
        ):
            return None
        return parts[2]

    def __insert_in_cluster_order(
        self,
        group: _ParameterGroup,
        parameter: nn.Parameter,
        cluster_order: dict[int, int],
    ) -> None:
        desired_order = cluster_order[id(parameter)]
        insertion_index = len(group["params"])
        for index, existing in enumerate(group["params"]):
            existing_order = cluster_order.get(id(existing))
            if existing_order is None:
                continue
            if existing_order > desired_order:
                insertion_index = index
                break
            insertion_index = index + 1

        if "param_names" in group:
            labels = group["param_names"]
            if not OptimizerStateSchema.is_name_list(labels) or len(labels) != len(
                group["params"]
            ):
                raise RuntimeError(
                    "Cannot safely synchronize Neuron optimizer param_names because "
                    "they are not aligned with params."
                )
            if any(
                self.names_by_id.get(id(existing)) != label
                for existing, label in zip(group["params"], labels, strict=True)
            ):
                raise RuntimeError(
                    "Cannot derive names for new Neuron optimizer parameters because "
                    "the owning group does not use fully-qualified module names."
                )
            try:
                name = self.names_by_id[id(parameter)]
            except KeyError as error:
                raise RuntimeError(
                    "Cannot safely synchronize optimizer param_names for a "
                    "dynamic Neuron parameter that is not registered on the "
                    "Lightning module."
                ) from error
            labels.insert(insertion_index, name)
        group["params"].insert(insertion_index, parameter)

    def __warn_about_unoptimized_parameters(
        self, locations: _ParameterLocations
    ) -> None:
        for parameters in self.cluster_parameters.values():
            missing_count = sum(
                1
                for parameter in parameters
                if parameter.requires_grad
                and id(parameter) not in locations
                and id(parameter) not in self.private_ids
            )
            if missing_count:
                warnings.warn(
                    f"NeuronClusterOptimizerSyncCallback found {missing_count} "
                    "trainable NeuronCluster parameters missing from every optimizer; "
                    "their existing same-role parameters do not identify one unique "
                    "optimizer parameter group, so these parameters will not be trained.",
                    stacklevel=1,
                )
