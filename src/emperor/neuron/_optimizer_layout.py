from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from torch import nn
from torch.optim import Optimizer

from emperor.neuron._optimizer_state import OptimizerStateSchema, StateRecord
from emperor.neuron._validation.optimizer_layout import OptimizerLayoutValidator

OPTIMIZER_LAYOUT_CHECKPOINT_KEY = "emperor_neuron_optimizer_layout"


@dataclass(frozen=True)
class _SavedGroup:
    payload: StateRecord
    names: list[str]
    parameter_ids: list[object]
    parameter_names: list[str] | None

    @classmethod
    def from_payload(cls, payload: StateRecord, names: list[str]) -> _SavedGroup:
        return cls(
            payload,
            names,
            cast(list[object], payload["params"]),
            cast(list[str] | None, payload.get("param_names")),
        )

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
    VALIDATOR = OptimizerLayoutValidator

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
        cls.VALIDATOR.validate_capture_count(optimizers, saved_optimizer_states)
        parameter_names = {
            id(parameter): name for name, parameter in module.named_parameters()
        }
        groups_by_optimizer = [
            cls.__capture_groups(optimizer, saved, parameter_names)
            for optimizer, saved in zip(optimizers, saved_optimizer_states, strict=True)
        ]
        if previous_names:
            for optimizer, groups in zip(optimizers, groups_by_optimizer, strict=True):
                for live, saved in zip(optimizer.param_groups, groups, strict=True):
                    saved.refresh_canonical_labels(live, previous_names)
        layouts = [
            {
                "parameter_names": [group.names for group in groups],
                "sync_policy": OptimizerStateSchema.ROLE_SYNC_POLICY,
            }
            for groups in groups_by_optimizer
        ]
        return {"version": OptimizerStateSchema.LAYOUT_VERSION, "optimizers": layouts}

    @classmethod
    def __capture_groups(
        cls,
        optimizer: Optimizer,
        saved_state: StateRecord,
        parameter_names_by_id: dict[int, str],
    ) -> list[_SavedGroup]:
        saved_groups = saved_state.get("param_groups")
        cls.VALIDATOR.validate_capture_group_count(saved_groups, optimizer)
        names_by_group = cls.__live_group_names(
            optimizer, parameter_names_by_id, saving=True
        )
        groups = cast(list[StateRecord], saved_groups)
        cls.VALIDATOR.validate_parameter_groups(
            groups, names_by_group, optimizer.param_groups
        )
        return [
            _SavedGroup.from_payload(group, names)
            for group, names in zip(groups, names_by_group, strict=True)
        ]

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
        self.VALIDATOR.validate_checkpoint(saved_optimizer_states, layout)
        layouts = cast(list[StateRecord], cast(StateRecord, layout)["optimizers"])
        self.VALIDATOR.validate_load_count(optimizers, layouts)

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
        cls.VALIDATOR.validate_checkpoint(saved_optimizer_states, layout)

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
        cls.VALIDATOR.validate_checkpoint_parameter_names(saved_names, parameters)

        live_groups = cls.__live_group_names(optimizer, names_by_id, saving=False)
        cls.VALIDATOR.validate_live_group_membership(
            live_groups, saved_groups, saved_names
        )
        return _NamedOptimizerMigration(
            optimizer, tuple(optimizer.param_groups), saved_groups, live_groups
        )

    @classmethod
    def __saved_groups(
        cls, saved_state: StateRecord, metadata: StateRecord
    ) -> tuple[_SavedGroup, ...]:
        cls.VALIDATOR.validate_sync_policy(metadata)
        groups = saved_state.get("param_groups")
        names = metadata["parameter_names"]
        cls.VALIDATOR.validate_group_metadata(groups, names)
        groups = cast(list[StateRecord], groups)
        names = cast(list[list[str]], names)
        cls.VALIDATOR.validate_parameter_groups(groups, names)
        return tuple(
            _SavedGroup.from_payload(group, group_names)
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
    VALIDATOR = OptimizerLayoutValidator

    optimizer_states: Sequence[StateRecord]
    scheduler_states: list[StateRecord]
    layout: StateRecord | None

    @classmethod
    def read(cls, checkpoint: StateRecord) -> OptimizerCheckpoint | None:
        optimizer_states = checkpoint.get("optimizer_states")
        if not isinstance(optimizer_states, (list, tuple)):
            return None
        cls.VALIDATOR.validate_optimizer_states(
            cast(Sequence[object], optimizer_states)
        )
        optimizer_states = cast(Sequence[StateRecord], optimizer_states)
        scheduler_states = checkpoint.get("lr_schedulers", [])
        cls.VALIDATOR.validate_scheduler_states(scheduler_states)
        layout = checkpoint.get(OPTIMIZER_LAYOUT_CHECKPOINT_KEY)
        cls.VALIDATOR.validate_layout_record(layout)
        saved = cls(
            optimizer_states,
            cast(list[StateRecord], scheduler_states),
            cast(StateRecord | None, layout),
        )
        if optimizer_states or layout is not None:
            cls.VALIDATOR.validate_checkpoint(optimizer_states, saved.named_layout())
        return saved

    def named_layout(self) -> StateRecord:
        self.VALIDATOR.validate_required_layout(self.layout)
        return cast(StateRecord, self.layout)
