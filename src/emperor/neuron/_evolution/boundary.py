from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol, cast
from weakref import WeakSet, ref

import torch
from torch import Tensor

from emperor.neuron._evolution.validation import NucleusPromotionValidator
from emperor.neuron._neuron.validation import NeuronValidator

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._neuron.core import Neuron
    from emperor.neuron._nucleus import Nucleus


class NucleusRegistration:
    """Keep the original registration maps for rollback without replaying hooks."""

    VALIDATOR = NucleusPromotionValidator

    def __init__(self, site: Neuron) -> None:
        # A None student can be a plain attribute before its first registration.
        state = vars(site)
        self.snapshots = [
            (current, current.copy())
            for current in (state, state["_modules"], state["_buffers"])
        ]

    def restore(self) -> None:
        for namespace, original in self.snapshots:
            namespace.clear()
            namespace.update(original)

    @classmethod
    def attach(cls, site: Neuron, student: Nucleus) -> None:
        previous = cls(site)
        try:
            site.student = student
            cls.VALIDATOR.validate_registration(site.student, student, "student")
        except BaseException:
            previous.restore()
            raise


class _HookTarget(Protocol):
    def register_hook(self, ticket: _PendingBackward, /) -> object: ...


class _PendingBackward:
    """Autograd owns the ticket. The site holds neither tensors nor graphs."""

    complete = False

    def __call__(self, *gradients: object) -> None:
        engine = getattr(getattr(torch, "_C", None), "_autograd", None)
        retained = getattr(engine, "_get_current_graph_task_keep_graph", None)
        if retained is not None and not retained():
            # A later hook or upstream node can still fail. The engine runs
            # final callbacks only on a successful graph task.
            execution = getattr(torch.autograd.Variable, "_execution_engine", None)
            if execution is not None:
                execution.queue_callback(self.__finish)

    def __finish(self) -> None:
        self.complete = True


class NucleusBoundary:
    """One shared boundary per cluster, or one for a standalone neuron."""

    VALIDATOR = NeuronValidator
    active = False
    replaced = False

    def __init__(self, *, clustered: bool = False) -> None:
        self.clustered = clustered
        self.__pending: WeakSet[_PendingBackward] | None = None
        self.__owner: ref[NeuronCluster] | None = None

    def bind(self, owner: NeuronCluster) -> None:
        self.__owner = ref(owner)

    @property
    def owner(self) -> NeuronCluster | None:
        return self.__owner() if self.__owner is not None else None

    def __getstate__(self) -> dict[str, bool]:
        return {"clustered": self.clustered, "replaced": self.replaced}

    def __setstate__(self, state: dict[str, bool]) -> None:
        self.__init__(clustered=state["clustered"])
        self.replaced = state.get("replaced", False)

    @property
    def busy(self) -> bool:
        return self.active or bool(
            self.__pending and any(not task.complete for task in self.__pending)
        )

    @contextmanager
    def processing(self) -> Generator[None, None, None]:
        if self.replaced:
            self.VALIDATOR.validate_replacement_replay()
        previous = self.active
        self.active = True
        try:
            yield
        finally:
            self.active = previous

    def track(
        self,
        output: Tensor,
        loss: Tensor | None = None,
        probabilities: Tensor | None = None,
    ) -> None:
        if not torch.is_grad_enabled():
            return
        # Hidden state, routing probabilities and loss can have independent
        # graphs. A backward through one does not release the others.
        for value in (output, loss, probabilities):
            if value is not None and value.requires_grad:
                if self.__pending is None:
                    self.__pending = WeakSet()
                ticket = _PendingBackward()
                self.__pending.add(ticket)
                # grad(..., value) can reach the tensor without traversing
                # its producer. Track the producer's execution when present.
                node = value.grad_fn
                target = value if node is None else node
                cast(_HookTarget, target).register_hook(ticket)
