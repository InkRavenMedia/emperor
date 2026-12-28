"""Sparse classifier calls, shared across compatible comparisons in one pass."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn

from emperor.supervision._context import Stream, SupervisionContext
from emperor.supervision._operations import ViewOperations
from emperor.supervision._teacher import Reference

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._context import Event
    from emperor.supervision._teacher import MovingAverage

    class _DeviceRandom(Protocol):
        def get_rng_state(self, device: torch.device) -> Tensor: ...
        def set_rng_state(self, state: Tensor, device: torch.device) -> None: ...


class Readouts:
    def __init__(
        self,
        student: SupervisionContext,
        classifier: nn.Module | None,
        averages: dict[float, MovingAverage],
    ) -> None:
        # Snapshot mutable head state and stochastic draws before the live
        # readout advances its decay schedule or consumes any dropout draws.
        device = student.rows.device
        self.device = device
        self.cpu_rng = torch.random.get_rng_state() if classifier is not None else None
        self.accelerator: tuple[_DeviceRandom, Tensor] | None = None
        if classifier is not None and device.type != "cpu":
            backend = cast("_DeviceRandom", torch.get_device_module(device))
            self.accelerator = backend, backend.get_rng_state(device)
        self.classifier = (
            Reference.replica(classifier) if classifier is not None else None
        )
        self.averages = averages
        self.count = student.rows.numel()
        self.errors: Tensor | None = None
        self.cache: dict[tuple[int, float | None, bool], Tensor] = {}
        self.tracked: set[int] = set()

    def task_outputs(
        self, student: SupervisionContext, logits: Tensor | None, errors: Tensor | None
    ) -> None:
        self.errors = errors
        if logits is not None:
            output = student.events[Stream("", 0)][1]
            self.cache[(id(output.hidden), None, True)] = logits

    def packed(
        self, head: nn.Module, views: list[tuple[Event, float | None]]
    ) -> Tensor:
        """Classify compatible views once and retain each readout by event identity."""
        unique = {(id(event.hidden), decay): event for event, decay in views}
        inputs = torch.cat([event.hidden[:, 0] for event in unique.values()])
        rows = torch.cat(
            [event.rows + i * self.count for i, event in enumerate(unique.values())]
        )
        scope = SupervisionContext(rows, batch_size=self.count, view_count=len(unique))
        weights: dict[float, dict[int, Tensor]] = {}
        for _, decay in unique:
            if decay is not None and decay not in weights:
                weights[decay] = dict[int, Tensor](self.averages[decay].bindings(head))
        banks = [weights[d] if d is not None else {} for _, d in unique]
        with (
            SupervisionContext.bind(scope),
            ViewOperations(scope, banks, [False] * len(unique), 0, inputs, None),
        ):
            result = head(inputs)
        parts = result.split([event.rows.numel() for event in unique.values()])
        for key, part in zip(unique, parts, strict=True):
            self.cache[(*key, True)] = part
        return parts[0]

    def current(self, source: Event, target: Event, binding: Binding) -> None:
        # A caller may have already supplied the ordinary task logits.
        if (id(source.hidden), None, True) in self.cache or (
            id(target.hidden),
            binding.decay,
            True,
        ) in self.cache:
            return
        assert self.classifier is not None
        with Reference.isolate(source.hidden.device, gradients=True):
            self.restore_rng()
            self.packed(
                Reference.replica(self.classifier),
                [(source, None), (target, binding.decay)],
            )

    def restore_rng(self) -> None:
        assert self.cpu_rng is not None
        torch.random.set_rng_state(self.cpu_rng)
        if self.accelerator is not None:
            backend, state = self.accelerator
            backend.set_rng_state(state, self.device)

    def student(self, event: Event) -> Tensor:
        return self.__classify(event, None, True)

    def reference(self, event: Event, binding: Binding) -> Tensor:
        key = (id(event.hidden), binding.decay, True)
        if not binding.joint and (
            key in self.cache
            or (binding.decay is None and id(event.hidden) in self.tracked)
        ):
            return self.__classify(event, binding.decay, True).detach()
        return self.__classify(event, binding.decay, binding.joint)

    def __classify(self, event: Event, decay: float | None, gradients: bool) -> Tensor:
        key = (id(event.hidden), decay, gradients)
        if key not in self.cache:
            assert self.classifier is not None and self.cpu_rng is not None
            average = self.averages[decay] if decay is not None else None
            with Reference.isolate(event.hidden.device, gradients=gradients):
                self.restore_rng()
                head = Reference.replica(self.classifier, average)
                self.cache[key] = head(event.hidden[:, 0])
        return self.cache[key]
