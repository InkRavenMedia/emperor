"""Reversible method instrumentation for an individual monitored object."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial, update_wrapper


class _ObservedMethod:
    """Keep the original binding until the last independent observer leaves."""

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
        # Rebuild from the original so no surviving callback retains a removed one.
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


class MonitorMethodBindings:
    """Own one monitor's subscriptions on a single object."""

    def __init__(self, owner: object) -> None:
        self._owner = owner
        self._methods: dict[str, _ObservedMethod] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._methods)

    def observe(self, name: str, observer: Callable[..., object]) -> None:
        """Pass the previously bound method to the observer before call arguments."""
        if name in self._methods:
            raise ValueError(f"{name} already has an observer in this registration.")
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
