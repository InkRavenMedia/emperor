"""Sparse classifier calls, shared across compatible comparisons in one pass."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn

from emperor.supervision._context import Stream
from emperor.supervision._teacher import Reference

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._context import Event, SupervisionContext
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
        self.cpu_rng = torch.random.get_rng_state() if classifier is not None else None
        self.accelerator: tuple[_DeviceRandom, Tensor] | None = None
        if classifier is not None and device.type != "cpu":
            backend = cast("_DeviceRandom", torch.get_device_module(device))
            self.accelerator = backend, backend.get_rng_state(device)
        self.classifier = (
            Reference.replica(classifier) if classifier is not None else None
        )
        self.averages = averages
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
                torch.random.set_rng_state(self.cpu_rng)
                if self.accelerator is not None:
                    backend, state = self.accelerator
                    backend.set_rng_state(state, event.hidden.device)
                head = Reference.replica(self.classifier, average)
                self.cache[key] = head(event.hidden[:, 0])
        return self.cache[key]
