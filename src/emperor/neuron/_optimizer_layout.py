from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from torch import nn
from torch.optim import Optimizer

from emperor.neuron._optimizer_state import OptimizerStateSchema, StateRecord

OPTIMIZER_LAYOUT_CHECKPOINT_KEY = "emperor_neuron_optimizer_layout"
_OPTIMIZER_LAYOUT_VERSION = 1
_ROLE_SYNC_POLICY = "role"


@dataclass(frozen=True)
class _SavedGroup:
    payload: StateRecord
    names: list[str]
    parameter_ids: list[object]
    parameter_names: list[str] | None

    @classmethod
    def validate(
        cls, payload: StateRecord, names: object, seen_ids: set[int]
    ) -> _SavedGroup:
        parameter_ids = payload.get("params")
        if (
            not OptimizerStateSchema.is_name_list(names)
            or not OptimizerStateSchema.is_list(parameter_ids)
            or len(names) != len(parameter_ids)
        ):
            raise RuntimeError("Invalid named Neuron optimizer group metadata.")
        for parameter_id in parameter_ids:
            if type(parameter_id) is not int or parameter_id < 0:
                raise RuntimeError("Invalid named Neuron optimizer parameter ID.")
            if parameter_id in seen_ids:
                raise RuntimeError("Duplicate named Neuron optimizer parameter ID.")
            seen_ids.add(parameter_id)
        parameter_names = payload.get("param_names")
        if parameter_names is not None and (
            not OptimizerStateSchema.is_name_list(parameter_names)
            or len(parameter_names) != len(names)
        ):
            raise RuntimeError("Invalid named Neuron optimizer param_names metadata.")
        return cls(payload, names, parameter_ids, parameter_names)

    def refresh_canonical_labels(
        self, live_group: StateRecord, previous_names: dict[int, str]
    ) -> None:
        labels = self.parameter_names
        if (
            labels is None
            or labels == self.names
            or labels != live_group.get("param_names")
        ):
            return
        # A containing module can gain or lose an alias between synchronization
        # and save. Preserve custom labels and the live optimizer's shared list.
        parameters = live_group["params"]
        if OptimizerStateSchema.is_list(parameters) and all(
            previous_names.get(id(parameter)) == label
            for parameter, label in zip(parameters, labels, strict=True)
        ):
            self.payload["param_names"] = self.names.copy()

    def put_in_live_order(self, live_names: list[str]) -> None:
        index_by_name = {name: index for index, name in enumerate(self.names)}
        saved_indices = [index_by_name[name] for name in live_names]
        self.payload["params"] = [self.parameter_ids[index] for index in saved_indices]
        if self.parameter_names is not None:
            self.payload["param_names"] = [
                self.parameter_names[index] for index in saved_indices
            ]

    def restore(self) -> None:
        self.payload["params"] = self.parameter_ids
        if self.parameter_names is not None:
            self.payload["param_names"] = self.parameter_names


@dataclass(frozen=True)
class _NamedOptimizerMigration:
    optimizer: Optimizer
    original_groups: tuple[StateRecord, ...]
    saved_groups: tuple[_SavedGroup, ...]
    live_group_names: list[list[str]]

    def apply(self) -> None:
        for group, names in zip(self.saved_groups, self.live_group_names, strict=True):
            group.put_in_live_order(names)

    def restore_payload(self) -> None:
        for group in self.saved_groups:
            group.restore()


class NeuronOptimizerNamedLayout:
    def __init__(self) -> None:
        self._migrations: list[_NamedOptimizerMigration] = []

    @classmethod
    def capture(
        cls,
        module: nn.Module,
        optimizers: Sequence[Optimizer],
        saved_optimizer_states: Sequence[StateRecord],
        previous_names: dict[int, str] | None = None,
    ) -> StateRecord:
        if len(optimizers) != len(saved_optimizer_states):
            raise RuntimeError(
                "Cannot save Neuron optimizer layout metadata: the live and "
                "serialized optimizer counts differ."
            )
        parameter_names = {
            id(parameter): name for name, parameter in module.named_parameters()
        }
        groups_by_optimizer = [
            cls.__capture_groups(optimizer, saved, parameter_names)
            for optimizer, saved in zip(optimizers, saved_optimizer_states, strict=True)
        ]
        # Validate all optimizers before updating any serialized group.
        if previous_names:
            for optimizer, groups in zip(optimizers, groups_by_optimizer, strict=True):
                for live, saved in zip(optimizer.param_groups, groups, strict=True):
                    saved.refresh_canonical_labels(live, previous_names)
        layouts = [
            {
                "parameter_names": [group.names for group in groups],
                "sync_policy": _ROLE_SYNC_POLICY,
            }
            for groups in groups_by_optimizer
        ]
        return {"version": _OPTIMIZER_LAYOUT_VERSION, "optimizers": layouts}

    @classmethod
    def __capture_groups(
        cls,
        optimizer: Optimizer,
        saved_state: StateRecord,
        parameter_names_by_id: dict[int, str],
    ) -> list[_SavedGroup]:
        saved_groups = saved_state.get("param_groups")
        if not OptimizerStateSchema.is_record_list(saved_groups) or len(
            saved_groups
        ) != len(optimizer.param_groups):
            raise RuntimeError(
                "Cannot save Neuron optimizer layout metadata: the live and "
                "serialized parameter-group counts differ."
            )
        names_by_group = cls.__live_group_names(
            optimizer, parameter_names_by_id, saving=True
        )
        seen_names: set[str] = set()
        seen_ids: set[int] = set()
        groups: list[_SavedGroup] = []
        for live_group, saved_group, names in zip(
            optimizer.param_groups, saved_groups, names_by_group, strict=True
        ):
            saved_ids = saved_group.get("params")
            if not OptimizerStateSchema.is_list(saved_ids) or len(saved_ids) != len(
                names
            ):
                raise RuntimeError(
                    "Cannot save Neuron optimizer layout metadata: a live and "
                    "serialized parameter-group size differs."
                )
            for group, source in ((live_group, "live"), (saved_group, "serialized")):
                labels = group.get("param_names")
                if labels is not None and (
                    not OptimizerStateSchema.is_name_list(labels)
                    or len(labels) != len(names)
                ):
                    raise RuntimeError(
                        "Cannot save Neuron optimizer layout metadata: "
                        f"{source} param_names are not aligned with params."
                    )
            if len(set(names)) != len(names) or seen_names.intersection(names):
                raise RuntimeError(
                    "Cannot save Neuron optimizer layout metadata: a parameter "
                    "appears more than once in an optimizer."
                )
            seen_names.update(names)
            groups.append(_SavedGroup.validate(saved_group, names, seen_ids))
        return groups

    @staticmethod
    def __live_group_names(
        optimizer: Optimizer, names_by_id: dict[int, str], *, saving: bool
    ) -> list[list[str]]:
        try:
            return [
                [names_by_id[id(parameter)] for parameter in group["params"]]
                for group in optimizer.param_groups
            ]
        except KeyError as error:
            if saving:
                raise RuntimeError(
                    "Cannot save Neuron optimizer layout metadata: every optimizer "
                    "parameter must be registered on the Lightning module."
                ) from error
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: every live optimizer "
                "parameter must be registered on the Lightning module."
            ) from error

    def prepare_for_load(
        self,
        module: nn.Module,
        optimizers: Sequence[Optimizer],
        saved_optimizer_states: Sequence[StateRecord],
        layout: object,
    ) -> None:
        self.clear()
        layouts = self.__validated_optimizer_layouts(saved_optimizer_states, layout)
        if len(optimizers) != len(layouts):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: optimizer counts differ."
            )

        parameters = dict(module.named_parameters())
        names_by_id = {id(parameter): name for name, parameter in parameters.items()}
        self._migrations = [
            self.__build_migration(
                optimizer, saved_state, metadata, parameters, names_by_id
            )
            for optimizer, saved_state, metadata in zip(
                optimizers, saved_optimizer_states, layouts, strict=True
            )
        ]
        try:
            for migration in self._migrations:
                migration.apply()
        except BaseException:
            self.clear()
            raise

    @classmethod
    def validate_checkpoint(
        cls, saved_optimizer_states: Sequence[StateRecord], layout: object
    ) -> None:
        cls.__validated_optimizer_layouts(saved_optimizer_states, layout)

    @staticmethod
    def __validated_optimizer_layouts(
        saved_optimizer_states: Sequence[StateRecord], layout: object
    ) -> list[StateRecord]:
        if not OptimizerStateSchema.is_state_record(layout) or set(layout) != {
            "version",
            "optimizers",
        }:
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")
        version = layout["version"]
        if type(version) is not int or version != _OPTIMIZER_LAYOUT_VERSION:
            raise RuntimeError(
                f"Unsupported named Neuron optimizer layout metadata version: {version!r}."
            )
        layouts = layout["optimizers"]
        if not OptimizerStateSchema.is_record_list(layouts):
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")
        if len(saved_optimizer_states) != len(layouts):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: optimizer counts differ."
            )
        return layouts

    @classmethod
    def __build_migration(
        cls,
        optimizer: Optimizer,
        saved_state: StateRecord,
        metadata: StateRecord,
        parameters: dict[str, nn.Parameter],
        names_by_id: dict[int, str],
    ) -> _NamedOptimizerMigration:
        saved_groups = cls.__saved_groups(saved_state, metadata)
        saved_names = [name for group in saved_groups for name in group.names]
        if any(name not in parameters for name in saved_names):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: a saved parameter "
                "name is absent from the reconstructed model."
            )
        if len(saved_names) != len(set(saved_names)):
            raise RuntimeError(
                "Invalid named Neuron optimizer layout: duplicate parameter name."
            )

        live_groups = cls.__live_group_names(optimizer, names_by_id, saving=False)
        live_names = [name for group_names in live_groups for name in group_names]
        if len(live_names) != len(set(live_names)) or set(live_names) != set(
            saved_names
        ):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: configured parameter "
                "membership differs from the checkpoint."
            )
        if len(live_groups) != len(saved_groups):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: configured "
                "parameter-group counts differ from the checkpoint."
            )
        for live_names, group in zip(live_groups, saved_groups, strict=True):
            if set(live_names) != set(group.names):
                raise RuntimeError(
                    "Cannot load named Neuron optimizer state: configured "
                    "parameter-group membership differs from the checkpoint."
                )
        return _NamedOptimizerMigration(
            optimizer, tuple(optimizer.param_groups), saved_groups, live_groups
        )

    @staticmethod
    def __saved_groups(
        saved_state: StateRecord, metadata: StateRecord
    ) -> tuple[_SavedGroup, ...]:
        if set(metadata) != {"parameter_names", "sync_policy"}:
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")
        if metadata["sync_policy"] != _ROLE_SYNC_POLICY:
            raise RuntimeError("Invalid named Neuron optimizer sync policy.")
        groups = saved_state.get("param_groups")
        names = metadata["parameter_names"]
        if (
            not OptimizerStateSchema.is_record_list(groups)
            or not OptimizerStateSchema.is_list(names)
            or len(groups) != len(names)
        ):
            raise RuntimeError("Invalid named Neuron optimizer group metadata.")
        seen_ids: set[int] = set()
        return tuple(
            _SavedGroup.validate(group, group_names, seen_ids)
            for group, group_names in zip(groups, names, strict=True)
        )

    def optimizer_requires_completion(self, optimizer: Optimizer) -> bool:
        return any(migration.optimizer is optimizer for migration in self._migrations)

    def complete_optimizer_load(self, optimizer: Optimizer) -> None:
        remaining: list[_NamedOptimizerMigration] = []
        for migration in self._migrations:
            if migration.optimizer is optimizer:
                migration.restore_payload()
            else:
                remaining.append(migration)
        self._migrations = remaining

    def clear(self) -> None:
        for migration in self._migrations:
            migration.optimizer.param_groups[:] = migration.original_groups
            migration.restore_payload()
        self._migrations.clear()


@dataclass(frozen=True)
class OptimizerCheckpoint:
    optimizer_states: Sequence[StateRecord]
    scheduler_states: list[StateRecord]
    layout: StateRecord | None

    @classmethod
    def read(cls, checkpoint: StateRecord) -> OptimizerCheckpoint | None:
        optimizer_states = checkpoint.get("optimizer_states")
        # Preserve the admitted container's identity across repeated load hooks.
        if not OptimizerStateSchema.is_optimizer_state_sequence(optimizer_states):
            if isinstance(optimizer_states, (list, tuple)):
                raise RuntimeError("Invalid Neuron optimizer checkpoint states.")
            return None
        scheduler_states = checkpoint.get("lr_schedulers", [])
        if not OptimizerStateSchema.is_record_list(scheduler_states):
            raise RuntimeError("Invalid Neuron scheduler checkpoint states.")
        layout = checkpoint.get(OPTIMIZER_LAYOUT_CHECKPOINT_KEY)
        if layout is not None and not OptimizerStateSchema.is_state_record(layout):
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")
        saved = cls(optimizer_states, scheduler_states, layout)
        if optimizer_states or layout is not None:
            NeuronOptimizerNamedLayout.validate_checkpoint(
                optimizer_states, saved.require_layout()
            )
        return saved

    def require_layout(self) -> StateRecord:
        if self.layout is None:
            raise RuntimeError(
                "Neuron optimizer checkpoints require canonical named-layout "
                "metadata; this checkpoint uses a retired optimizer layout."
            )
        return self.layout
