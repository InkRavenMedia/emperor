from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.layers import LayerState
from emperor.sampler import SamplerModel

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
        self._sender_loss: Tensor | None = None
        self._relative_error: Tensor | None = None
        self._metrics: dict[str, Tensor] = {}
        self._samplers: dict[Neuron, tuple[SamplerModel, ...]] = {}

    @staticmethod
    def collecting(neuron: Neuron) -> bool:
        return (
            neuron.training
            and torch.is_grad_enabled()
            and (
                getattr(neuron, "updates", None) is None
                or LocalLearningBatch.is_active()
            )
        )

    @staticmethod
    def versioned(neuron: Neuron) -> bool:
        return (
            getattr(neuron, "updates", None) is not None
            and torch.is_grad_enabled()
            and LocalLearningBatch.is_active()
        )

    @classmethod
    def capture(
        cls, neuron: Neuron, output: Tensor, loss: Tensor | None = None
    ) -> Tensor | None:
        current = cls._active.get()
        if current is None:
            return loss
        return current.capture(neuron, output, loss)

    @contextmanager
    def visit(
        self, neuron: Neuron, rows: Tensor, edge: Tensor, valid: Tensor
    ) -> Generator[Tensor, None, None]:
        if not self.collecting(neuron):
            if self.versioned(neuron) and not self._metrics:
                self._metrics["visits"] = edge.new_zeros((), dtype=torch.long)
            yield edge.detach()
            return
        active = ActiveVisit(neuron, self.versioned(neuron))
        incoming = edge.detach().requires_grad_(True)
        token = self._active.set(active)
        try:
            try:
                yield incoming
            finally:
                self._active.reset(token)
            restored = active.restored
            if restored is None or restored.shape != incoming.shape:
                raise RuntimeError(
                    "Local feedback requires an aligned restored Nucleus output."
                )
            feedback = self.__feedback(neuron, rows, edge, valid, incoming, restored)
            if active.updating:
                self.__update(active, feedback, incoming)
            elif feedback is not None:
                self.visits.append(feedback)
        finally:
            if active.updating:
                self.__detach_observations(neuron)

    def __detach_observations(self, neuron: Neuron) -> None:
        if neuron not in self._samplers:
            modules = cast(
                "Iterator[tuple[str, torch.nn.Module]]", neuron.named_modules()
            )
            self._samplers[neuron] = tuple(
                child
                for name, child in modules
                if isinstance(child, SamplerModel)
                and name.startswith(("nucleus.", "sequence_compressor.", "feedback."))
            )
        for sampler in self._samplers[neuron]:
            loss = sampler.get_auxiliary_loss()
            if loss.requires_grad:
                sampler.sampler_model.set_auxiliary_loss(loss.detach())

    def __feedback(
        self,
        neuron: Neuron,
        rows: Tensor,
        edge: Tensor,
        valid: Tensor,
        incoming: Tensor,
        restored: Tensor,
    ) -> VisitFeedback | None:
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
                return None

        local = restored.detach().requires_grad_(True)
        predictions = feedback(local, valid, memory_input, memory_valid)
        return VisitFeedback(
            config,
            edge,
            incoming,
            restored,
            local,
            valid,
            predictions,
            memory_valid,
        )

    def __update(
        self, active: ActiveVisit, feedback: VisitFeedback | None, incoming: Tensor
    ) -> None:
        neuron = active.neuron
        updates = neuron.updates
        assert updates is not None
        metrics: dict[str, Tensor] = {}
        self._relative_error = None
        local = None
        if feedback is not None:
            if getattr(neuron, "readiness", None) is not None:
                self._relative_error = feedback.relative_error()
            local, outer = LocalGradientCoordinator.visit_losses(feedback, metrics)
            self._sender_loss = LayerState.sum_losses(self._sender_loss, outer)
        if active.private_loss is not None:
            metrics["private_loss"] = LayerState.sum_losses(
                active.private_loss.detach(), metrics.get("private_loss")
            )
        objective = LayerState.sum_losses(local, active.private_loss)
        norm = updates.visit(neuron, objective)
        one = incoming.new_ones((), dtype=torch.long)
        metrics["visits"] = one
        metrics["eligible_visits"] = one * int(
            objective is not None and objective.requires_grad
        )
        metrics["local_steps"] = one * int(norm is not None)
        metrics["skipped_updates"] = one * int(norm is None)
        if norm is not None:
            metrics["local_gradient_norm"] = norm.detach()
        for key, value in metrics.items():
            previous = self._metrics.get(key)
            if previous is not None:
                value = (
                    torch.hypot(previous, value)
                    if key.endswith("_norm")
                    else previous + value
                )
            self._metrics[key] = value

    def reconstruction_error(self) -> Tensor:
        if self._relative_error is not None:
            return self._relative_error
        return self.visits[-1].relative_error()

    def add_readiness(self, loss_sum: Tensor, count: int | Tensor) -> None:
        self.readiness.append((loss_sum, count))

    def finish(self) -> Tensor | None:
        if self.memory is not None:
            self.memory.clear()
        elif not self.visits and not self._metrics:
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
            if self._metrics:
                if metrics is not None:
                    metrics.update(self._metrics)
                    if memory_elements is not None:
                        metrics.setdefault(
                            "memory_matches", torch.zeros_like(memory_elements)
                        )
                objective = self._sender_loss
            elif self.visits:
                objective = LocalGradientCoordinator(
                    self.visits, memory_elements, metrics
                ).loss()
            else:
                return None
            if self.readiness:
                amount = torch.stack([value for value, _ in self.readiness]).sum()
                count = sum(size for _, size in self.readiness)
                readiness = amount / count
                if metrics is not None:
                    metrics["readiness_loss"] = readiness.detach()
                objective = readiness if objective is None else objective + readiness
            return objective
        finally:
            self.clear()

    def clear(self) -> None:
        if self.memory is not None:
            self.memory.clear()
            self.memory = None
        self.visits.clear()
        self.readiness.clear()
        self._relative_error = None
        self._sender_loss = None
        self._metrics.clear()
        self._samplers.clear()
