from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from typing import Protocol

    from torch import nn

    class _ForwardValidator(Protocol):
        def validate_conditional_forward(self, model: nn.Module, /) -> None: ...

    class _Participant(Protocol):
        VALIDATOR: _ForwardValidator


@dataclass(slots=True)
class DistributedForward:
    """Track models that can synchronize across ranks inside their forward."""

    owner: nn.Module | None
    __instances: ClassVar[WeakValueDictionary[int, nn.Module]] = WeakValueDictionary()
    __active: ClassVar[ContextVar[DistributedForward | None]] = ContextVar(
        "distributed_forward", default=None
    )

    @classmethod
    def register(cls, model: nn.Module) -> None:
        cls.__instances[id(model)] = model

    @classmethod
    def __may_have_participants(cls) -> bool:
        # A standalone block can call the sole live participant. Only that
        # participant's own active forward rules out a nested one.
        if len(cls.__instances) != 1:
            return bool(cls.__instances)
        scope = cls.__active.get()
        owner = scope.owner if scope is not None else None
        return owner is None or cls.__instances.get(id(owner)) is not owner

    @classmethod
    @contextmanager
    def bind(cls, model: nn.Module) -> Generator[bool, None, None]:
        from torch import distributed

        if not distributed.is_available() or not distributed.is_initialized():
            yield False
            return
        scope = cls(model)
        token = cls.__active.set(scope)
        try:
            yield cls.__may_have_participants()
        finally:
            # Context copies also see this scope. Expire the shortcut there.
            scope.owner = None
            cls.__active.reset(token)

    @classmethod
    def check_conditional(cls, *roots: nn.Module) -> None:
        cls.check_modules(child for root in roots for child in root.modules())

    @classmethod
    def check_modules(cls, modules: Iterable[nn.Module]) -> None:
        if not cls.__may_have_participants():
            return
        from torch import distributed

        if not distributed.is_available() or not distributed.is_initialized():
            return
        # A stopping policy can also reach a participant outside its own
        # subtree through the bound task readout. Inspect live owners here
        # so replacement, copying and changes of policy all take effect.
        for child in modules:
            validator = getattr(type(child), "VALIDATOR", None)
            if hasattr(validator, "validate_conditional_forward"):
                cast("_Participant", child).VALIDATOR.validate_conditional_forward(
                    child
                )
