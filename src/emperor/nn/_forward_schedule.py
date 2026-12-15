"""Coordinate forward counters through bound access and shared execution scopes."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from enum import Enum

import torch
from torch import Tensor, nn


class ForwardScheduleCounterOptions(Enum):
    """Registered counters coordinated during forward execution."""

    WARMUP_STEP = "warmup_step"
    DECAY_STEP = "decay_step"
    FORWARD_CALL_PROGRESS = "forward_call_progress"


_CounterKey = tuple[nn.Module, ForwardScheduleCounterOptions]
_active_group: ContextVar[_ScheduleGroup | None] = ContextVar(
    "emperor_forward_schedule_group", default=None
)
_active_run: ContextVar[_ScheduleGroups | None] = ContextVar(
    "emperor_forward_schedule_run", default=None
)
_frozen: ContextVar[bool] = ContextVar("emperor_forward_schedule_frozen", default=False)
_batched_calls: ContextVar[tuple[int, int] | None] = ContextVar(
    "emperor_batched_calls", default=None
)


class _ScheduleGroups:
    def __init__(self) -> None:
        self.parent = _active_group.get()
        self.initial: dict[_CounterKey, Tensor] = {}
        self.completed: dict[_CounterKey, Tensor] = {}

    def read_initial(self, key: _CounterKey) -> Tensor:
        if key not in self.initial:
            module, counter = key
            value = (
                self.parent.read(key)
                if self.parent is not None
                else getattr(module, counter.value)
            )
            self.initial[key] = value.detach().clone()
        return self.initial[key]

    @contextmanager
    def group(self) -> Generator[None, None, None]:
        group = _ScheduleGroup(self)
        token = _active_group.set(group)
        try:
            yield
            for key, value in group.values.items():
                self.completed[key] = torch.maximum(
                    self.completed.get(key, self.read_initial(key)), value
                )
        finally:
            _active_group.reset(token)

    def commit(self) -> None:
        for (module, counter), value in self.completed.items():
            ForwardSchedule(module).set_value(counter, value)


class _ScheduleGroup:
    def __init__(self, owner: _ScheduleGroups) -> None:
        self.owner = owner
        self.values: dict[_CounterKey, Tensor] = {}

    def read(self, key: _CounterKey) -> Tensor:
        return self.values.get(key, self.owner.read_initial(key))


class ForwardSchedule:
    """Access one owner's registered counters within shared execution scopes.

    The owner retains its buffers and checkpoint names. This plain Python helper
    holds the owner, so counter reads follow buffer replacement and device moves
    without registering another neural-network child.
    """

    def __init__(self, module: nn.Module) -> None:
        self._module = module

    @staticmethod
    def __validate_counter(counter: object) -> None:
        if not isinstance(counter, ForwardScheduleCounterOptions):
            raise TypeError("counter must be a ForwardScheduleCounterOptions member")

    def value(self, counter: ForwardScheduleCounterOptions) -> Tensor:
        self.__validate_counter(counter)
        group = _active_group.get()
        value = (
            getattr(self._module, counter.value)
            if group is None
            else group.read((self._module, counter))
        )
        # Schedule buffers can advance before backward; autograd needs a snapshot.
        return value.detach().clone()

    def set_value(
        self, counter: ForwardScheduleCounterOptions, value: Tensor | int
    ) -> None:
        self.__validate_counter(counter)
        if _frozen.get():
            return
        buffer: Tensor = getattr(self._module, counter.value)
        value = torch.as_tensor(value, dtype=buffer.dtype, device=buffer.device)
        group = _active_group.get()
        if group is None:
            buffer.copy_(value)
        else:
            group.values[(self._module, counter)] = value.detach().clone()

    def run_value(self, counter: ForwardScheduleCounterOptions) -> Tensor:
        """Read the initial value for an adaptive schedule in this recurrent run."""
        self.__validate_counter(counter)
        run = _active_run.get()
        if run is None:
            return self.value(counter)
        return run.read_initial((self._module, counter)).detach().clone()

    @staticmethod
    @contextmanager
    def batched_calls(count: int, rows_per_call: int) -> Generator[None, None, None]:
        token = _batched_calls.set((count, rows_per_call))
        try:
            yield
        finally:
            _batched_calls.reset(token)

    @staticmethod
    def independent_calls() -> tuple[int, int] | None:
        if _active_run.get() is not None or _frozen.get():
            return None
        return _batched_calls.get()

    def set_run_value(
        self, counter: ForwardScheduleCounterOptions, value: Tensor | int
    ) -> None:
        """Defer an adaptive schedule update until the outer recurrent run succeeds."""
        self.__validate_counter(counter)
        if _frozen.get():
            return
        run = _active_run.get()
        if run is None:
            self.set_value(counter, value)
            return
        key = (self._module, counter)
        initial = run.read_initial(key)
        value = torch.as_tensor(value, dtype=initial.dtype, device=initial.device)
        run.completed[key] = (
            torch.maximum(run.completed.get(key, initial), value).detach().clone()
        )

    @staticmethod
    @contextmanager
    def grouped_calls() -> Generator[
        Callable[[], AbstractContextManager[None]], None, None
    ]:
        """Replay each independent group's counters and commit their greatest progress.

        Unused schedules do not advance. A failed grouped execution discards pending
        updates; successful execution never sums progress across independent groups.
        """
        groups = _ScheduleGroups()
        yield groups.group
        groups.commit()

    @staticmethod
    @contextmanager
    def freeze() -> Generator[None, None, None]:
        """Use current schedule values without advancing them during generation."""
        token = _frozen.set(True)
        try:
            yield
        finally:
            _frozen.reset(token)

    @staticmethod
    @contextmanager
    def once_per_recurrent_run() -> Generator[None, None, None]:
        """Share one adaptive decay step across nested recurrent invocations.

        Only run_value/set_run_value participate; depth-growth counters retain
        their separate lifecycle. Warmup and decay advance only for schedules
        actually executed, once after the outermost successful recurrent call.
        """
        if _active_run.get() is not None:
            yield
            return
        run = _ScheduleGroups()
        token = _active_run.set(run)
        try:
            yield
        finally:
            _active_run.reset(token)
        run.commit()

    @staticmethod
    @contextmanager
    def preserve_updates() -> Generator[None, None, None]:
        """Restore deferred schedule updates after a provisional recurrent branch."""
        run, group = _active_run.get(), _active_group.get()
        pending_run = run.completed.copy() if run is not None else {}
        pending_group = group.values.copy() if group is not None else {}
        try:
            yield
        finally:
            if run is not None:
                run.completed.clear()
                run.completed.update(pending_run)
            if group is not None:
                group.values.clear()
                group.values.update(pending_group)
