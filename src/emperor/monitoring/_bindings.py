from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial, update_wrapper
from typing import TypeVar, cast

from emperor.monitoring._validation import MonitorValidator

_Observation = TypeVar("_Observation", bound=Callable[[], None])


@dataclass
class _ObservationScope:
    owner: object
    pending: dict[MonitorMethodBindings, Callable[[], None]] = field(
        default_factory=dict
    )


_active_scope: ContextVar[_ObservationScope | None] = ContextVar(
    "emperor_monitor_observations", default=None
)


class _ObservedMethod:
    def __init__(self, owner: object, name: str) -> None:
        self.owner = owner
        self.name = name
        self._original: Callable[..., object] = getattr(owner, name)
        self._was_local = name in vars(owner)
        self._local_value = vars(owner).get(name)
        self._observers: dict[MonitorMethodBindings, Callable[..., object]] = {}
        self._dispatch = self._original
        update_wrapper(self, self._original, updated=())
        setattr(owner, name, self)

    def attach(
        self, registration: MonitorMethodBindings, observer: Callable[..., object]
    ) -> None:
        self._observers[registration] = observer
        self._dispatch = partial(observer, self._dispatch)

    def detach(self, registration: MonitorMethodBindings) -> None:
        del self._observers[registration]
        self._dispatch = self._original
        for observer in self._observers.values():
            self._dispatch = partial(observer, self._dispatch)
        if self._observers or vars(self.owner).get(self.name) is not self:
            return
        if self._was_local:
            setattr(self.owner, self.name, self._local_value)
        else:
            delattr(self.owner, self.name)

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self._dispatch(*args, **kwargs)

    def __deepcopy__(self, memo: dict[int, object]) -> Callable[..., object]:
        # A copied model must call its own implementation, without retaining
        # registrations or trainer callbacks that belong to the live model.
        return deepcopy(self._original, memo)


class MonitorMethodBindings:
    VALIDATOR = MonitorValidator

    def __init__(self, owner: object) -> None:
        self._owner = owner
        self._methods: dict[str, _ObservedMethod] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._methods)

    @staticmethod
    @contextmanager
    def defer_observations(owner: object) -> Iterator[None]:
        if owner is None:
            yield
            return
        scope = _ObservationScope(owner)
        token = _active_scope.set(scope)
        try:
            yield
            for binding, publish in scope.pending.items():
                if binding.names:
                    publish()
        finally:
            scope.pending.clear()
            _active_scope.reset(token)

    def pending_observation(
        self, create: Callable[[], _Observation]
    ) -> _Observation | None:
        # All observed methods on one registration share a single pending
        # observation. Unrelated owners keep their normal publication timing.
        scope = _active_scope.get()
        if scope is None or scope.owner is not self._owner:
            return None
        if self not in scope.pending:
            scope.pending[self] = create()
        return cast(_Observation, scope.pending[self])

    def observe(self, name: str, observer: Callable[..., object]) -> None:
        self.VALIDATOR.validate_observer_registration(name, self._methods)
        method = vars(self._owner).get(name)
        if (
            not isinstance(method, _ObservedMethod)
            or method.owner is not self._owner
            or method.name != name
        ):
            method = _ObservedMethod(self._owner, name)
        method.attach(self, observer)
        self._methods[name] = method

    def restore(self) -> None:
        for method in reversed(self._methods.values()):
            method.detach(self)
        self._methods.clear()
