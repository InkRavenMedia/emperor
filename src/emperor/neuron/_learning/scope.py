from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .batch import LocalLearningBatch
from .gradients import LocalGradientCoordinator
from .memory import VisitMemory
from .records import ActiveVisit, VisitFeedback

if TYPE_CHECKING:
    from emperor.neuron._neuron.core import Neuron


class LocalLearningPass:
    _active: ContextVar[ActiveVisit | None] = ContextVar(
        "active_neuron_visit", default=None
    )

    def __init__(self) -> None:
        self.memory: VisitMemory | None = None
        self.visits: list[VisitFeedback] = []
        self.readiness: list[tuple[Tensor, int | Tensor]] = []

    @classmethod
    def capture(cls, neuron: Neuron, output: Tensor) -> None:
        current = cls._active.get()
        if current is not None:
            current.capture(neuron, output)

    @contextmanager
    def visit(
        self, neuron: Neuron, rows: Tensor, edge: Tensor, valid: Tensor
    ) -> Generator[Tensor, None, None]:
        if not neuron.training or not torch.is_grad_enabled():
            yield edge.detach()
            return
        active = ActiveVisit(neuron)
        incoming = edge.detach().requires_grad_(True)
        token = self._active.set(active)
        try:
            yield incoming
        finally:
            self._active.reset(token)
        restored = active.restored
        if restored is None or restored.shape != incoming.shape:
            raise RuntimeError(
                "Local feedback requires an aligned restored Nucleus output."
            )
        self.__record(neuron, rows, edge, valid, incoming, restored)

    def __record(
        self,
        neuron: Neuron,
        rows: Tensor,
        edge: Tensor,
        valid: Tensor,
        incoming: Tensor,
        restored: Tensor,
    ) -> None:
        feedback = neuron.feedback
        if feedback is None:
            raise RuntimeError("A local visit requires a registered feedback module.")
        config = feedback.cfg
        memory_input = memory_valid = None
        if config.memory is not None:
            if self.memory is None:
                self.memory = VisitMemory(incoming.device)
            memory_input, memory_valid = self.memory.recall_and_store(
                neuron, rows, incoming, valid
            )
            if config.reconstruction is None and (
                memory_valid is None or not memory_valid.any()
            ):
                return

        local = restored.detach().requires_grad_(True)
        predictions = feedback(local, valid, memory_input, memory_valid)
        self.visits.append(
            VisitFeedback(
                config,
                edge,
                incoming,
                restored,
                local,
                valid,
                predictions,
                memory_valid,
            )
        )

    def reconstruction_error(self) -> Tensor:
        return self.visits[-1].relative_error()

    def add_readiness(self, loss_sum: Tensor, count: int | Tensor) -> None:
        self.readiness.append((loss_sum, count))

    def finish(self) -> Tensor | None:
        if self.memory is not None:
            self.memory.clear()
        elif not self.visits:
            return None
        if LocalLearningBatch.collect(self):
            return None
        return self.resolve()

    def resolve(self, metrics: dict[str, Tensor] | None = None) -> Tensor | None:
        try:
            memory_elements = (
                self.memory.element_count if self.memory is not None else None
            )
            if metrics is not None and memory_elements is not None:
                metrics["memory_elements"] = memory_elements
            if not self.visits:
                return None
            objective = LocalGradientCoordinator(
                self.visits, memory_elements, metrics
            ).loss()
            if self.readiness:
                amount = torch.stack([value for value, _ in self.readiness]).sum()
                count = sum(size for _, size in self.readiness)
                readiness = amount / count
                if metrics is not None:
                    metrics["readiness_loss"] = readiness.detach()
                objective = objective + readiness
            return objective
        finally:
            self.clear()

    def clear(self) -> None:
        if self.memory is not None:
            self.memory.clear()
            self.memory = None
        self.visits.clear()
        self.readiness.clear()
