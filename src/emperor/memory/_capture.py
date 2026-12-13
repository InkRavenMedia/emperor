"""Forward-local gate observations for a monitored memory component."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from emperor.monitoring import MonitorMethodBindings

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


@dataclass
class _MemoryForward:
    gate_logits: Tensor | None = None


class MemoryForwardCapture:
    """Pair a memory output with its own gate, including on nested calls."""

    def __init__(
        self,
        memory: Module,
        record: Callable[[Module, tuple[object, ...], object, Tensor | None], None],
    ) -> None:
        self.bindings = MonitorMethodBindings(memory)
        self._record = record
        self._active = ContextVar[_MemoryForward | None]("memory_forward", default=None)

    @property
    def current(self) -> _MemoryForward | None:
        return self._active.get()

    def run(
        self,
        original: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        # A pre-hook or post-hook can itself call this memory. Isolate the
        # whole invocation, including a rejection before our pre-hook runs.
        token = self._active.set(None)
        try:
            return original(*args, **kwargs)
        finally:
            self._active.reset(token)

    def begin(self, _module: Module, _inputs: tuple[object, ...]) -> None:
        self._active.set(_MemoryForward())

    def capture_gate(
        self, _module: Module, _inputs: tuple[object, ...], output: object
    ) -> None:
        frame = self.current
        if frame is None:
            return
        gate_logits = self.hidden_tensor(output)
        if gate_logits is not None:
            frame.gate_logits = gate_logits.detach()

    @staticmethod
    def hidden_tensor(output: object) -> Tensor | None:
        if torch.is_tensor(output):
            return output
        hidden = getattr(output, "hidden", None)
        return hidden if torch.is_tensor(hidden) else None

    def finish(
        self, module: Module, inputs: tuple[object, ...], output: object
    ) -> None:
        frame = self.current
        self._active.set(None)
        if frame is not None and output is not None:
            self._record(module, inputs, output, frame.gate_logits)
