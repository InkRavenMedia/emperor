from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import cast

from torch.optim import Optimizer

from emperor.neuron._optimizer_state import OptimizerStateSchema, StateRecord
from emperor.neuron._validation.scheduler import (
    PER_GROUP_SEQUENCE_NAMES,
    OptimizerSchedulerValidator,
)


@dataclass(frozen=True)
class SchedulerGroupLoadBinding:
    scheduler: object
    saved_state: StateRecord | None
    optimizer: Optimizer


@dataclass(frozen=True)
class _SchedulerNode:
    VALIDATOR = OptimizerSchedulerValidator

    scheduler: object
    saved_state: StateRecord | None = None

    def walk(self) -> Iterator[_SchedulerNode]:
        yield self
        children = getattr(self.scheduler, "_schedulers", None)
        if not OptimizerStateSchema.is_list(children):
            children = []
        if self.saved_state is None:
            for child in children:
                yield from _SchedulerNode(child).walk()
            return
        saved_children = self.saved_state.get("_schedulers", [])
        self.VALIDATOR.validate_scheduler_children(saved_children, children)
        for child, saved in zip(
            children, cast(list[StateRecord], saved_children), strict=True
        ):
            yield from _SchedulerNode(child, saved).walk()


@dataclass(frozen=True)
class SchedulerGroupRemoval:
    VALIDATOR = OptimizerSchedulerValidator

    scheduler: object
    removed_group_indices: tuple[int, ...]
    previous_group_count: int

    @classmethod
    def plan(
        cls,
        scheduler: object,
        removed_group_indices: tuple[int, ...],
        *,
        previous_group_count: int,
    ) -> SchedulerGroupRemoval:
        removal = cls(scheduler, removed_group_indices, previous_group_count)
        cls.VALIDATOR.validate_group_removal(
            (node.scheduler for node in _SchedulerNode(scheduler).walk()),
            removed_group_indices,
            previous_group_count,
        )
        return removal

    @property
    def __remaining_group_count(self) -> int:
        return self.previous_group_count - len(self.removed_group_indices)

    def apply(self) -> None:
        if not self.removed_group_indices:
            return
        self.VALIDATOR.validate_group_removal(
            (node.scheduler for node in _SchedulerNode(self.scheduler).walk()),
            self.removed_group_indices,
            self.previous_group_count,
        )
        indices = sorted(self.removed_group_indices, reverse=True)
        for node in _SchedulerNode(self.scheduler).walk():
            namespace: StateRecord = vars(node.scheduler)
            for name in PER_GROUP_SEQUENCE_NAMES:
                values = namespace.get(name)
                if (
                    not OptimizerStateSchema.is_list(values)
                    or len(values) == self.__remaining_group_count
                ):
                    continue
                for index in indices:
                    del values[index]


@dataclass(frozen=True)
class _ListSnapshot:
    original_list: list[object]
    original_values: tuple[object, ...]

    def restore(self) -> None:
        self.original_list[:] = self.original_values


@dataclass(frozen=True)
class _NamespaceSnapshot:
    namespace: StateRecord
    original_items: tuple[tuple[str, object], ...]
    list_snapshots: tuple[_ListSnapshot, ...]

    @classmethod
    def capture(cls, namespace: StateRecord) -> _NamespaceSnapshot:
        return cls(
            namespace=namespace,
            original_items=tuple(namespace.items()),
            list_snapshots=tuple(
                _ListSnapshot(original_list=values, original_values=tuple(values))
                for values in namespace.values()
                if OptimizerStateSchema.is_list(values)
            ),
        )

    def restore(self) -> None:
        for list_snapshot in reversed(self.list_snapshots):
            list_snapshot.restore()
        self.namespace.clear()
        self.namespace.update(self.original_items)


class _SchedulerSnapshots:
    VALIDATOR = OptimizerSchedulerValidator

    def __init__(self) -> None:
        self.__namespaces: dict[int, _NamespaceSnapshot] = {}

    def capture_live(self, scheduler: object) -> None:
        for node in _SchedulerNode(scheduler).walk():
            self.__capture_object(node.scheduler)
            namespace: StateRecord = vars(node.scheduler)
            for value in namespace.values():
                candidates = value if OptimizerStateSchema.is_list(value) else [value]
                for candidate in candidates:
                    if callable(candidate):
                        self.__capture_object(candidate)

    def __capture_object(self, value: object) -> None:
        namespace = getattr(value, "__dict__", None)
        if OptimizerStateSchema.is_state_record(namespace):
            self.__capture_namespace(namespace)

    def __capture_namespace(self, namespace: StateRecord) -> None:
        if id(namespace) not in self.__namespaces:
            self.__namespaces[id(namespace)] = _NamespaceSnapshot.capture(namespace)

    def capture_saved(self, binding: SchedulerGroupLoadBinding) -> None:
        group_count = len(binding.optimizer.param_groups)
        for node in _SchedulerNode(binding.scheduler, binding.saved_state).walk():
            if node.saved_state is None:
                continue
            self.VALIDATOR.validate_saved_group_sequences(
                node.scheduler, node.saved_state, group_count
            )
            self.__capture_namespace(node.saved_state)

    def restore(self) -> None:
        for snapshot in reversed(self.__namespaces.values()):
            snapshot.restore()
        self.__namespaces.clear()


@dataclass
class _SchedulerMigration:
    optimizer: Optimizer
    live: _SchedulerSnapshots = field(default_factory=_SchedulerSnapshots)
    payload: _SchedulerSnapshots = field(default_factory=_SchedulerSnapshots)
    optimizer_loaded: bool = False

    def capture(self, binding: SchedulerGroupLoadBinding) -> None:
        self.live.capture_live(binding.scheduler)
        self.payload.capture_saved(binding)

    def restore(self) -> None:
        self.payload.restore()
        self.live.restore()


class NeuronSchedulerMutationTransaction:
    def __init__(self) -> None:
        self._snapshots = _SchedulerSnapshots()

    def prepare(self, schedulers: list[object]) -> None:
        self.clear()
        for scheduler in schedulers:
            self._snapshots.capture_live(scheduler)

    def commit(self, *, commit_optimizer: Callable[[], None] | None = None) -> None:
        # A processor swap keeps both snapshots until all fallible work is done.
        released = _SchedulerSnapshots()
        if commit_optimizer is not None:
            commit_optimizer()
        self._snapshots = released

    def clear(self) -> None:
        self._snapshots.restore()


class NeuronSchedulerCheckpointReconciler:
    VALIDATOR = OptimizerSchedulerValidator

    def __init__(self) -> None:
        self._migrations: list[_SchedulerMigration] = []

    def bind_checkpoint(
        self,
        schedulers: list[object],
        saved_states: list[StateRecord],
        optimizers: list[Optimizer],
    ) -> None:
        self.VALIDATOR.validate_scheduler_count(saved_states, schedulers)
        bindings: list[SchedulerGroupLoadBinding] = []
        for scheduler, saved in zip(schedulers, saved_states, strict=True):
            owner = getattr(scheduler, "optimizer", None)
            if isinstance(owner, Optimizer) and any(owner is opt for opt in optimizers):
                bindings.append(SchedulerGroupLoadBinding(scheduler, saved, owner))
        self.prepare_for_load(bindings)

    def prepare_for_load(
        self,
        bindings: list[SchedulerGroupLoadBinding],
    ) -> None:
        self.clear()
        migrations: dict[int, _SchedulerMigration] = {}
        for binding in bindings:
            optimizer_id = id(binding.optimizer)
            if optimizer_id not in migrations:
                migrations[optimizer_id] = _SchedulerMigration(binding.optimizer)
            migrations[optimizer_id].capture(binding)
        self._migrations = list(migrations.values())

    def optimizer_requires_completion(self, optimizer: Optimizer) -> bool:
        return any(migration.optimizer is optimizer for migration in self._migrations)

    def mark_optimizer_loaded(self, optimizer: Optimizer) -> None:
        for migration in self._migrations:
            if migration.optimizer is optimizer:
                migration.optimizer_loaded = True

    def commit_loaded(self) -> None:
        self._migrations = [
            migration
            for migration in self._migrations
            if not migration.optimizer_loaded
        ]

    def clear(self) -> None:
        for migration in reversed(self._migrations):
            migration.restore()
        self._migrations.clear()
