"""Forward-local gate observations for a monitored memory component."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from emperor.monitoring import MonitorMethodBindings

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


@dataclass
class _MemoryForward:
    gate_logits: Tensor | None = None
    executing: bool = False
    token: Token[_MemoryForward | None] = field(init=False)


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

    def begin(self, _module: Module, _inputs: tuple[object, ...]) -> None:
        frame = _MemoryForward()
        frame.token = self._active.set(frame)

    def run(
        self,
        original: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        frame = self.current
        if frame is None or frame.executing:
            return original(*args, **kwargs)
        frame.executing = True
        try:
            return original(*args, **kwargs)
        finally:
            frame.executing = False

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
        # A rejecting pre-hook can run before begin. Its always-call hook sees
        # the caller's still-executing frame and must leave that frame intact.
        if frame is None or frame.executing:
            return
        self._active.reset(frame.token)
        if output is not None:
            self._record(module, inputs, output, frame.gate_logits)
