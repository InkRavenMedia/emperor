from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import zip_longest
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
_GroupOwners: TypeAlias = dict[tuple[int, int], tuple[Optimizer, _ParameterGroup]]
_PathOwners: TypeAlias = dict[str, tuple[int, _GroupOwners]]
_ParameterSignature: TypeAlias = tuple[str, int, bool]
_ClusterSignature: TypeAlias = tuple[_ParameterSignature, ...]


@dataclass(frozen=True)
class OptimizerMembership:
    neuron_names: dict[int, set[str]]
    parameter_ids: dict[int, set[int]]
    signatures: dict[int, _ClusterSignature]
    names_by_id: dict[int, str]
    ids_by_name: dict[str, int]
    external_alias_ids: set[int]
    post_wrap_parameter_ids: set[int]

    @classmethod
    def empty(cls) -> OptimizerMembership:
        return cls({}, {}, {}, {}, {}, set(), set())

    @classmethod
    def cluster_signature(cls, cluster: NeuronCluster) -> _ClusterSignature:
        return tuple(cls.__parameter_signatures(cluster))

    @staticmethod
    def __parameter_signatures(cluster: NeuronCluster) -> Iterator[_ParameterSignature]:
        for name, parameter in cluster.named_parameters(remove_duplicate=False):
            yield name, id(parameter), parameter.requires_grad

    def has_changed(self, clusters: Sequence[NeuronCluster]) -> bool:
        for cluster in clusters:
            if self.neuron_names.get(id(cluster)) != set(cluster.cluster.keys()):
                return True
            previous = self.signatures.get(id(cluster))
            if previous is None:
                return True
            current = self.__parameter_signatures(cluster)
            if any(old != new for old, new in zip_longest(previous, current)):
                return True
        return False


@dataclass(frozen=True)
class MembershipSnapshot:
    previous: OptimizerMembership
    previous_clusters: list[NeuronCluster]
    removed_ids: tuple[tuple[NeuronCluster, set[int]], ...]

    @classmethod
    def capture(
        cls,
        previous: OptimizerMembership,
        previous_clusters: list[NeuronCluster],
        live_clusters: Sequence[NeuronCluster],
    ) -> MembershipSnapshot:
        removed = tuple(
            (cluster, set(cluster.checkpoint_removed_parameter_ids))
            for cluster in live_clusters
        )
        return cls(previous, previous_clusters, removed)

    def restore(self) -> tuple[OptimizerMembership, list[NeuronCluster]]:
        for cluster, removed in self.removed_ids:
            cluster.checkpoint_removed_parameter_ids.update(removed)
        return self.previous, self.previous_clusters


@dataclass(frozen=True)
class _RetainedGroup:
    group: _ParameterGroup
    parameters: list[nn.Parameter]
    names: list[str] | None


@dataclass(frozen=True)
class OptimizerGroupChange:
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
    def __init__(
        self,
        previous: OptimizerMembership,
        module: nn.Module,
        clusters: Sequence[NeuronCluster],
        optimizers: Sequence[Optimizer],
        registered_ids: set[int] | None,
    ) -> None:
        self.previous = previous
        self.module = module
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
        self.previous_ids = {
            parameter_id
            for ids in previous.parameter_ids.values()
            for parameter_id in ids
        }
        self.replacements = self.__same_name_replacements()
        self.external_alias_ids, self.stale_ids = self.__classify_departures()

    def __classify_departures(self) -> tuple[set[int], set[int]]:
        # A site can disappear while another module still uses its weight.
        # Remember that ownership even for weights already wrapped by DDP.
        departed = self.previous_ids.union(self.previous.external_alias_ids)
        for cluster in self.clusters:
            departed.update(cluster.checkpoint_removed_parameter_ids)
        departed.difference_update(self.live_ids)
        external = {key for key in departed if key in self.names_by_id}
        return external, departed - external

    def plan_group_changes(self) -> list[OptimizerGroupChange]:
        topology_pruned = any(
            self.previous.neuron_names.get(key, set()) - names
            for key, names in self.neuron_names.items()
        )
        if not (
            self.stale_ids
            or topology_pruned
            or self.replacements
            or self.__canonical_names_changed()
        ):
            return []

        changes: list[OptimizerGroupChange] = []
        for optimizer in self.optimizers:
            groups = tuple(
                self.__retain_group(group) for group in self.__groups(optimizer)
            )
            removed_indices = tuple(
                index
                for index, retained in enumerate(groups)
                if retained.group["params"] and not retained.parameters
            )
            changes.append(
                OptimizerGroupChange(optimizer, groups, self.stale_ids, removed_indices)
            )
        return changes

    def __canonical_names_changed(self) -> bool:
        # A new first alias can rename any parameter in a mixed group.
        return any(
            self.names_by_id.get(parameter_id, previous_name) != previous_name
            for parameter_id, previous_name in self.previous.names_by_id.items()
        )

    def assign_new_parameters(self) -> OptimizerMembership:
        locations = self.__parameter_locations()
        pending = self.live_ids.difference(locations, self.private_ids)
        signatures = {
            id(cluster): OptimizerMembership.cluster_signature(cluster)
            for cluster in self.clusters
        }
        if pending:
            self.__assign_by_role(locations, pending, signatures)
            self.__warn_about_unoptimized_parameters(locations)

        membership = OptimizerMembership(
            neuron_names=self.neuron_names,
            parameter_ids=self.parameter_ids,
            signatures=signatures,
            names_by_id=self.names_by_id,
            ids_by_name={
                name: id(parameter)
                for name, parameter in self.parameters_by_name.items()
            },
            external_alias_ids=self.external_alias_ids,
            post_wrap_parameter_ids=self.__post_wrap_parameter_ids(),
        )
        for cluster in self.clusters:
            cluster.checkpoint_removed_parameter_ids.clear()
        return membership

    def __post_wrap_parameter_ids(self) -> set[int]:
        if self.registered_ids is None:
            return set()
        managed = self.live_ids.union(self.external_alias_ids)
        managed.difference_update(self.registered_ids)
        return managed

    @staticmethod
    def __groups(optimizer: Optimizer) -> list[_ParameterGroup]:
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
        candidates: dict[int, set[int]] = {}
        live_parameters = {
            id(parameter): parameter for parameter in self.parameters_by_name.values()
        }
        for name, parameter in self.parameters_by_name.items():
            old_id = self.previous.ids_by_name.get(name)
            if (
                old_id is None
                or old_id not in self.previous_ids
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
            if old_id in live_parameters:
                replacement_owners[old_id] = old_id
            replacement_owners[parameter_id] = old_id

        replacements: dict[int, list[nn.Parameter]] = {}
        for parameter_id, parameter in live_parameters.items():
            owner = replacement_owners.get(parameter_id)
            if owner is not None:
                replacements.setdefault(owner, []).append(parameter)
        return replacements

    def __retain_group(self, group: _ParameterGroup) -> _RetainedGroup:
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
        if not self.stale_ids and not self.replacements:
            if not canonical or labels is None:
                return _RetainedGroup(group, parameters, None)
            names = [
                self.names_by_id.get(id(parameter), label)
                for parameter, label in zip(parameters, labels, strict=True)
            ]
            return _RetainedGroup(group, parameters, names if names != labels else None)

        retained: list[nn.Parameter] = []
        retained_names: list[str] | None = [] if labels is not None else None
        for index, parameter in enumerate(parameters):
            replacements = self.replacements.get(id(parameter))
            if replacements is None:
                if id(parameter) in self.stale_ids:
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

    def __assign_by_role(
        self,
        locations: _ParameterLocations,
        pending: set[int],
        signatures: dict[int, _ClusterSignature],
    ) -> None:
        # Keep each registration separate until both existing and newly
        # grown clusters have supplied their local evidence.
        by_path: _PathOwners = {}
        for prefix, signature in self.__cluster_paths(signatures, pending):
            self.__plan_cluster_roles(prefix, signature, locations, pending, by_path)

        owners: dict[int, _GroupOwners] = {}
        for parameter_id, groups in by_path.values():
            if parameter_id in owners:
                groups = owners[parameter_id] | groups
            owners[parameter_id] = groups
        self.__apply_role_owners(owners, locations)

    def __cluster_paths(
        self, signatures: dict[int, _ClusterSignature], pending: set[int]
    ) -> Iterator[tuple[str, _ClusterSignature]]:
        active = {
            key: signature
            for key, signature in signatures.items()
            if not self.parameter_ids[key].isdisjoint(pending)
        }
        if len(active) == 1:
            yield "", next(iter(active.values()))
            return

        # PyTorch visits containers before children on every registered path.
        modules = cast(
            "Iterator[tuple[str, nn.Module]]",
            self.module.named_modules(remove_duplicate=False),
        )
        for path, module in modules:
            if id(module) in active:
                yield (f"{path}." if path else ""), active[id(module)]

    @classmethod
    def __plan_cluster_roles(
        cls,
        prefix: str,
        signature: _ClusterSignature,
        locations: _ParameterLocations,
        pending: set[int],
        by_path: _PathOwners,
    ) -> None:
        owners: dict[str, _GroupOwners] = {}
        missing: dict[str, list[tuple[str, int]]] = {}
        for name, parameter_id, _ in signature:
            role = cls.__neuron_role(name)
            if role is None:
                continue
            if parameter_id in pending:
                missing.setdefault(role, []).append((prefix + name, parameter_id))
            for optimizer, group in locations.get(parameter_id, []):
                owners.setdefault(role, {})[id(optimizer), id(group)] = optimizer, group

        for role, registrations in missing.items():
            if role in owners:
                # A local sibling outranks the same coordinate in a parent.
                for path, parameter_id in registrations:
                    by_path[path] = parameter_id, owners[role]
                continue

            # This cluster can itself grow before its first optimizer hook.
            # Seed new roles from its parent's matches without changing any
            # explicit group that the parent assigned to a particular site.
            inherited: _GroupOwners = {}
            for path, _ in registrations:
                if path in by_path:
                    inherited.update(by_path[path][1])
            if inherited:
                for path, parameter_id in registrations:
                    by_path.setdefault(path, (parameter_id, inherited))

    def __apply_role_owners(
        self, owners: dict[int, _GroupOwners], locations: _ParameterLocations
    ) -> None:
        # A tied child can appear earlier under another site. Use the same
        # first registration that supplies the checkpoint's canonical name.
        registration_order: dict[int, int] = {}
        if len(self.parameters_by_name) > len(self.names_by_id):
            registration_order = {
                parameter_id: index
                for index, parameter_id in enumerate(self.names_by_id)
                if parameter_id in self.live_ids
            }
        for cluster_id, parameters in self.cluster_parameters.items():
            if self.parameter_ids[cluster_id].isdisjoint(owners):
                continue
            order = {
                id(parameter): registration_order.get(id(parameter), index)
                for index, parameter in enumerate(parameters)
            }
            for parameter in parameters:
                groups = owners.pop(id(parameter), None)
                if groups and len(groups) == 1:
                    owner, group = next(iter(groups.values()))
                    self.__insert_in_cluster_order(group, parameter, order)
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
        reported: set[int] = set()
        for parameters in self.cluster_parameters.values():
            missing = {
                id(parameter)
                for parameter in parameters
                if parameter.requires_grad
                and id(parameter) not in locations
                and id(parameter) not in self.private_ids
                and id(parameter) not in reported
            }
            if missing:
                reported.update(missing)
                warnings.warn(
                    f"NeuronClusterOptimizerSyncCallback found {len(missing)} "
                    "trainable NeuronCluster parameters missing from every optimizer; "
                    "their existing same-role parameters do not identify one unique "
                    "optimizer parameter group, so these parameters will not be trained.",
                    stacklevel=1,
                )
