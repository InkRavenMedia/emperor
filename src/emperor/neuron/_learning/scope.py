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
        self.memory = VisitMemory()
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
        feedback = neuron.feedback
        if feedback is None:
            raise RuntimeError("A local visit requires a registered feedback module.")
        local = restored.detach().requires_grad_(True)
        memory_input = memory_valid = None
        if feedback.cfg.memory is not None:
            memory_input, memory_valid = self.memory.recall_and_store(
                neuron, rows, incoming, valid
            )
        predictions = feedback(local, valid, memory_input, memory_valid)
        difference = (predictions.reconstruction - incoming.detach()).masked_fill(
            ~valid[..., None], 0
        )
        self.visits.append(
            VisitFeedback(
                feedback.cfg,
                edge,
                incoming,
                restored,
                local,
                valid,
                predictions,
                difference.square(),
                memory_valid,
            )
        )

    def reconstruction_error(self) -> Tensor:
        return self.visits[-1].relative_error()

    def add_readiness(self, loss_sum: Tensor, count: int | Tensor) -> None:
        self.readiness.append((loss_sum, count))

    def finish(self) -> Tensor | None:
        self.memory.clear()
        if not self.visits or LocalLearningBatch.collect(self):
            return None
        return self.resolve()

    def resolve(self, metrics: dict[str, Tensor] | None = None) -> Tensor:
        try:
            objective = LocalGradientCoordinator(self.visits, metrics).loss()
            if self.readiness:
                amount = torch.stack([value for value, _ in self.readiness]).sum()
                count = sum(size for _, size in self.readiness)
                readiness = amount / count
                if metrics is not None:
                    metrics["readiness_loss"] = readiness.detach()
                objective = objective + readiness
            return objective
        finally:
            self.visits.clear()
            self.readiness.clear()
