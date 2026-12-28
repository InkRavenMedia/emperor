from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import cast

from torch import Tensor, nn

from emperor._validation import DistributedForward
from emperor.nn._validation import TaskReadoutContextValidator

_Readout = Callable[[Tensor, Tensor | None], Tensor]
_ReadoutModules = tuple[nn.Module | None, ...]


class TaskReadoutContext:
    VALIDATOR = TaskReadoutContextValidator
    _OPERATION = "Task prediction"

    spatial_mask: ContextVar[Tensor | None] = ContextVar(
        "emperor_spatial_mask", default=None
    )
    _current: ContextVar[tuple[_Readout, _ReadoutModules] | None] = ContextVar(
        "emperor_task_readout", default=None
    )

    @classmethod
    @contextmanager
    def bind(
        cls,
        readout: _Readout,
        mask: Tensor | None = None,
        *,
        modules: _ReadoutModules = (),
    ) -> Generator[None, None, None]:
        if isinstance(readout, nn.Module):
            modules = (readout, *modules)
        token = cls._current.set((readout, modules))
        mask_token = cls.spatial_mask.set(mask)
        try:
            yield
        finally:
            cls._current.reset(token)
            cls.spatial_mask.reset(mask_token)

    @classmethod
    def require(cls) -> _Readout:
        binding = cls._current.get()
        cls.VALIDATOR.validate_readout_binding(binding, cls._OPERATION)
        cls.check_bound_modules()
        return cast("tuple[_Readout, _ReadoutModules]", binding)[0]

    @classmethod
    def bound_modules(cls) -> tuple[nn.Module, ...]:
        binding = cls._current.get()
        if binding is None:
            return ()
        return tuple(module for module in binding[1] if module is not None)

    @classmethod
    def check_bound_modules(cls) -> None:
        binding = cls._current.get()
        if binding is None:
            return
        readout, modules = binding
        if not modules:
            return
        token = cls._current.set((readout, ()))
        try:
            DistributedForward.check_conditional(
                *(module for module in modules if module is not None)
            )
        finally:
            cls._current.reset(token)
