"""Shared, reversible probes for attention stage methods."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from emperor.monitoring import MonitorMethodBindings


@dataclass(frozen=True)
class AttentionMethodObserver:
    """Observe one method call without changing its arguments or result."""

    before_call: Callable[[tuple[object, ...], dict[str, object]], object]
    after_call: Callable[[object, object], None] | None = None
    on_exit: Callable[[object], None] | None = None


class _AttentionMethodProbe:
    """Own one installed method wrapper and all of its observers."""

    def __init__(self, owner: object, method_name: str) -> None:
        original_method = getattr(owner, method_name, None)
        if not callable(original_method):
            raise AttributeError(
                f"{type(owner).__name__}.{method_name} must be callable for "
                "attention monitoring."
            )

        self._observers: dict[int, AttentionMethodObserver] = {}
        self._next_observer_id = 0
        self._bindings = MonitorMethodBindings(owner)
        self._bindings.observe(method_name, self.__observe)

    @property
    def observer_count(self) -> int:
        return len(self._observers)

    def add_observer(self, observer: AttentionMethodObserver) -> int:
        observer_id = self._next_observer_id
        self._next_observer_id += 1
        self._observers[observer_id] = observer
        return observer_id

    def remove_observer(self, observer_id: int) -> bool:
        return self._observers.pop(observer_id, None) is not None

    def restore_original_method(self) -> None:
        self._bindings.restore()

    def __observe(
        self,
        original: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        observer_calls: list[tuple[AttentionMethodObserver, object]] = []
        try:
            for observer in tuple(self._observers.values()):
                observer_calls.append((observer, observer.before_call(args, kwargs)))
            result = original(*args, **kwargs)
            for observer, call in observer_calls:
                if observer.after_call is not None:
                    observer.after_call(call, result)
            return result
        finally:
            for observer, call in reversed(observer_calls):
                if observer.on_exit is not None:
                    observer.on_exit(call)


class AttentionMethodInstrumentation:
    """Share method probes and restore them after their final subscription."""

    def __init__(self) -> None:
        self._probes: dict[tuple[int, str], _AttentionMethodProbe] = {}

    @property
    def probe_count(self) -> int:
        return len(self._probes)

    def subscribe(
        self,
        owner: object,
        method_name: str,
        observer: AttentionMethodObserver,
    ) -> Callable[[], None]:
        probe_key = (id(owner), method_name)
        probe = self._probes.get(probe_key)
        if probe is None:
            probe = _AttentionMethodProbe(owner, method_name)
            self._probes[probe_key] = probe
        # The bindings retain the owner until the last observer unsubscribes.

        observer_id = probe.add_observer(observer)
        return partial(self.__unsubscribe, probe_key, probe, observer_id)

    def __unsubscribe(
        self,
        probe_key: tuple[int, str],
        probe: _AttentionMethodProbe,
        observer_id: int,
    ) -> None:
        if not probe.remove_observer(observer_id) or probe.observer_count > 0:
            return
        probe.restore_original_method()
        self._probes.pop(probe_key)
