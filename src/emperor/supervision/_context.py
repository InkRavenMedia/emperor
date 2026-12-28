"""State belonging to one logical forward, including row identity through routing."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import torch
from torch import Tensor

from emperor.config import BaseOptions
from emperor.nn import ForwardSchedule
from emperor.supervision._layout import ProjectionLayout
from emperor.supervision._recurrence import RecurrentObservation


class SupervisionSite(BaseOptions):
    OUTPUT = 1
    LAYER = 2
    STACK = 3
    LINEAR = 4
    BLOCK = 5
    RECURRENT = 6
    NEURON = 7
    COMPRESSION = 8
    SLOT = 9
    ROUTER = 10


@dataclass(frozen=True, kw_only=True)
class SupervisionBatch:
    """Task-owned masks. Valid excludes protected positions. Support scores hidden content."""

    support: Tensor
    valid: Tensor
    labels: Tensor | None = None
    input_mask: Tensor | None = None
    token_module: str | None = None
    mask_ratio: float = 0.2


@dataclass(frozen=True)
class SupervisionTask:
    """Provide targets to an existing task call without changing its forward signature."""

    labels: Tensor | None = None
    enabled: bool = True
    owner: object | None = field(default=None, repr=False, compare=False)
    inputs: Tensor | None = field(default=None, repr=False, compare=False)
    _active: ClassVar[ContextVar[SupervisionTask | None]] = ContextVar(
        "emperor_task_targets", default=None
    )

    @classmethod
    def current(
        cls, owner: object | None = None, inputs: Tensor | None = None
    ) -> SupervisionTask:
        task = cls._active.get()
        if (
            task is None
            or (task.owner is not None and task.owner is not owner)
            or (task.inputs is not None and task.inputs is not inputs)
        ):
            return cls()
        return task

    @contextmanager
    def bind(self) -> Generator[None, None, None]:
        token = self._active.set(self)
        try:
            yield
        finally:
            self._active.reset(token)


@dataclass(frozen=True)
class Event:
    hidden: Tensor
    rows: Tensor
    tracked: bool
    valid: Tensor | None = None
    weights: Tensor | None = None
    branch_weight: float = 1.0
    router_inputs: Tensor | None = None
    active: Tensor | None = None
    order: int = 0


@dataclass(frozen=True)
class Stream:
    path: str
    visit: int
    branch: int = 0
    trajectory: tuple[int, ...] = ()
    invocation: int = 0


@dataclass(frozen=True)
class Message:
    rows: Tensor
    slots: Tensor
    hidden: Tensor


@dataclass(frozen=True)
class Mixture:
    hidden: Tensor
    gates: Tensor
    messages: tuple[Message, ...]


@dataclass
class SupervisionContext:
    """A scoped observation frame. A reference never sees the live frame."""

    _active: ClassVar[ContextVar[SupervisionContext | None]] = ContextVar(
        "emperor_supervision", default=None
    )

    rows: Tensor
    bypass: bool = False
    collect_cooperation: bool = False
    suspended: int = 0
    completed: int = 0
    visit: int = 0
    recurrence: RecurrentObservation = field(default_factory=RecurrentObservation)
    events: dict[Stream, dict[int, Event]] = field(
        default_factory=dict[Stream, dict[int, Event]]
    )
    mixtures: list[Mixture] = field(default_factory=list[Mixture])
    halts: dict[Stream, int | None] = field(default_factory=dict[Stream, int | None])
    run_slots: Callable[..., Any] | None = None
    layout: ProjectionLayout | None = None
    assignment_groups: Tensor | None = None
    low_precision: Callable[[Tensor], bool] | None = None
    attention_dropout: bool = False
    batch_size: int = 0
    view_count: int = 1
    bypass_views: tuple[int, ...] = ()
    slot_dimensions: tuple[int, int] | None = None

    @contextmanager
    def padded_slots(self, length: int, width: int) -> Generator[None, None, None]:
        previous = self.slot_dimensions
        self.slot_dimensions = (length, width)
        try:
            yield
        finally:
            self.slot_dimensions = previous

    @staticmethod
    def isolated_rng(device: torch.device) -> Any:
        from emperor.supervision._teacher import Reference

        return Reference.isolate(device, gradients=False)

    @contextmanager
    def projection(
        self, length: int, *, batch_first: bool, selected: Tensor | None = None
    ) -> Generator[None, None, None]:
        previous = self.layout
        self.layout = ProjectionLayout(self.rows.numel(), length, batch_first, selected)
        try:
            yield
        finally:
            self.layout = previous

    @classmethod
    def current(cls) -> SupervisionContext | None:
        return cls._active.get()

    @classmethod
    @contextmanager
    def bind(cls, context: SupervisionContext | None) -> Generator[None, None, None]:
        token = cls._active.set(context)
        try:
            yield
        finally:
            cls._active.reset(token)

    @contextmanager
    def select_rows(self, indices: Tensor, visit: int) -> Generator[None, None, None]:
        previous, old_visit = self.rows, self.visit
        active = self.recurrence.active
        self.rows = previous.index_select(0, indices)
        self.visit = visit
        try:
            if active is not None:
                self.recurrence.active = active.index_select(0, indices)
            with (
                ForwardSchedule.freeze()
                if self.batch_size and not (self.rows < self.batch_size).any()
                else nullcontext()
            ):
                yield
        finally:
            self.rows, self.visit = previous, old_visit
            self.recurrence.active = active

    def record_halt(self, path: str, *, skipped_layer: bool = False) -> None:
        # A skipped layer affects just this answer. A committed recurrent
        # halt excludes all subsequent answers of this particular loop.
        answers = self.recurrence.answers
        trajectory = answers if skipped_layer else answers[:-1]
        for branch in self.recurrence.branches:
            stream = Stream(path, self.visit, branch.index, trajectory)
            self.halts[stream] = None if skipped_layer else answers[-1]

    def halted_before(self, stream: Stream, index: int) -> bool:
        """Only skip an absent response when its enclosing computation really halted."""
        answers = (*stream.trajectory, index)
        for owner, last in self.halts.items():
            depth = len(owner.trajectory)
            if (
                owner.visit != stream.visit
                or (
                    stream.path != owner.path
                    and not stream.path.startswith(owner.path + ".")
                )
                or answers[:depth] != owner.trajectory
            ):
                continue
            # A deeper smooth handoff can split the owner's branch again.
            branch = stream.branch
            while branch > owner.branch:
                branch = (branch - 1) // 2
            if branch == owner.branch and (
                last is None or (depth < len(answers) and answers[depth] > last)
            ):
                return True
        return False

    def observe(
        self,
        path: str,
        hidden: Tensor,
        *,
        neuron: bool = False,
        valid: Tensor | None = None,
        weights: Tensor | None = None,
        tracked: bool | None = None,
        router_inputs: Tensor | None = None,
    ) -> None:
        enabled = torch.is_grad_enabled() if tracked is None else tracked
        self.completed += 1
        for branch in self.recurrence.branches:
            # A fresh inner recurrence starts on each enclosing transition.
            answers = self.recurrence.answers
            visit = 0 if neuron else self.visit
            trajectory = answers if neuron else answers[:-1]
            stream = Stream(path, visit, branch.index, trajectory)
            entries = self.events.setdefault(stream, {})
            if neuron and self.visit:
                index = self.visit
            elif answers:
                # Conditional layers can miss a step, and tied projections
                # can run twice in one step. Pair like invocations only.
                index = answers[-1]
                while index in entries:
                    stream = Stream(
                        path, visit, branch.index, trajectory, stream.invocation + 1
                    )
                    entries = self.events.setdefault(stream, {})
            else:
                index = len(entries) + 1
            entries[index] = Event(
                hidden,
                self.rows,
                enabled and branch.tracked,
                valid,
                weights,
                branch.weight,
                router_inputs,
                self.recurrence.active,
                self.completed,
            )

    def mixture(
        self, hidden: Tensor, probabilities: Tensor, branches: list[Any]
    ) -> None:
        if self.collect_cooperation and not self.suspended:
            messages = tuple(
                Message(
                    branch.rows,
                    branch.slots,
                    branch.tokens.pad_to(hidden.size(1)).hidden.detach(),
                )
                for branch in branches
            )
            self.mixtures.append(Mixture(hidden.detach(), probabilities, messages))

    def extract(
        self,
        packed: SupervisionContext,
        index: int,
        paths: set[str],
        mask: Tensor | None,
        gradients: bool,
    ) -> None:
        """Recover view-relative examples even when a route reordered or omitted rows."""
        size = self.rows.numel()
        start = index * size
        end = start + size
        weights = mask.float().mean(-1) if mask is not None else None
        self.halts.update(packed.halts)
        for stream, events in packed.events.items():
            if (
                stream.path
                and stream.path not in paths
                and not (self.collect_cooperation and stream.path == "#cooperation")
            ):
                continue
            for step, event in events.items():
                selected: Tensor | slice
                if event.rows is packed.rows:
                    selected = slice(start, end)
                    rows = self.rows
                    event_weights = weights
                else:
                    selected = (
                        ((event.rows >= start) & (event.rows < end)).nonzero().flatten()
                    )
                    if not selected.numel() and size:
                        continue
                    rows = event.rows[selected] - start
                    event_weights = None if weights is None else weights[rows]
                hidden = event.hidden[selected]
                self.events.setdefault(stream, {})[step] = replace(
                    event,
                    rows=rows,
                    hidden=hidden if gradients else hidden.detach(),
                    valid=None if event.valid is None else event.valid[selected],
                    active=None if event.active is None else event.active[selected],
                    weights=event_weights,
                    router_inputs=None
                    if event.router_inputs is None
                    else event.router_inputs[selected],
                )
        if self.collect_cooperation and index == 0:
            for mixture in packed.mixtures:
                messages: list[Message] = []
                for message in mixture.messages:
                    keep = message.rows < size
                    if keep.any():
                        messages.append(
                            Message(
                                message.rows[keep],
                                message.slots[keep],
                                message.hidden[keep],
                            )
                        )
                if messages:
                    self.mixtures.append(
                        Mixture(
                            mixture.hidden[:size], mixture.gates[:size], tuple(messages)
                        )
                    )

    def row_groups(self, count: int) -> Tensor | None:
        """Map physical rows (including compact projections) to independent views."""
        if not self.batch_size or not self.rows.numel():
            return None
        if (
            self.assignment_groups is not None
            and count == self.assignment_groups.numel()
        ):
            return self.assignment_groups
        groups = self.rows // self.batch_size
        layout = self.layout
        if layout is not None and count == (
            layout.selected.numel()
            if layout.selected is not None
            else layout.rows * layout.length
        ):
            return layout.flatten(
                groups[:, None, None].expand(-1, layout.length, 1)
            ).flatten()
        if count % self.rows.numel() == 0:
            return groups.repeat_interleave(count // self.rows.numel())
        return None

    @classmethod
    def task_state(cls, state: Any, count: int) -> Any:
        from emperor.supervision._packing import Batch

        task = cls.task_indices(count)
        if task is None:
            return state
        return Batch.take(state, count, task) if task.numel() else None

    @classmethod
    def groups_for(cls, count: int) -> Tensor | None:
        scope = cls.current()
        return scope.row_groups(count) if scope is not None else None

    @classmethod
    def task_indices(cls, count: int) -> Tensor | None:
        scope = cls.current()
        if scope is None:
            return None
        groups = scope.row_groups(count)
        return None if groups is None else (groups == 0).nonzero().flatten()

    @contextmanager
    def assignments(self, groups: Tensor | None) -> Generator[None, None, None]:
        previous = self.assignment_groups
        self.assignment_groups = groups
        try:
            with (
                ForwardSchedule.freeze()
                if groups is not None and not (groups == 0).any()
                else nullcontext()
            ):
                yield
        finally:
            self.assignment_groups = previous
