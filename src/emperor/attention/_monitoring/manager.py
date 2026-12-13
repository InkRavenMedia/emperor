"""Install attention probes and delimit their lifetime with forward hooks."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from emperor.attention._monitoring.diagnostics import (
    AttentionMonitorAdapter,
    resolve_attention_monitor_adapter,
)
from emperor.attention._monitoring.instrumentation import (
    AttentionMethodInstrumentation,
    AttentionMethodObserver,
)
from emperor.attention._monitoring.tracker import AttentionDiagnosticsTracker

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.utils.hooks import RemovableHandle

    from emperor.attention._monitoring.diagnostics import AttentionObservation


_SHARED_INSTRUMENTATION = AttentionMethodInstrumentation()


@dataclass
class _Capture:
    """One forward, including skipped calls nested inside a sampled call."""

    token: Token[_Capture | None] = field(init=False)
    tracker: AttentionDiagnosticsTracker | None = None
    in_forward: bool = False


class AttentionDiagnosticsTrackerManager:
    """Attach all stage observers and both forward hooks as one operation."""

    def __init__(
        self,
        method_instrumentation: AttentionMethodInstrumentation = _SHARED_INSTRUMENTATION,
    ) -> None:
        self._method_instrumentation = method_instrumentation
        self._attachments = ExitStack()
        self._module_names: list[str] = []
        self._hooks: list[RemovableHandle] = []
        self._subscription_count = 0

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(self._module_names)

    @property
    def hook_count(self) -> int:
        return len(self._hooks)

    @property
    def subscription_count(self) -> int:
        """Number of observed projection and scoring stages."""
        return self._subscription_count

    def attach(
        self,
        module_name: str,
        attention_module: Module,
        should_capture: Callable[[], bool],
        observation_recorder: Callable[[str, Module, AttentionObservation], None],
        monitor_adapter: AttentionMonitorAdapter | None = None,
    ) -> None:
        adapter = monitor_adapter or resolve_attention_monitor_adapter(attention_module)
        current: ContextVar[_Capture | None] = ContextVar(module_name, default=None)

        def begin_forward(_module: Module, _inputs: tuple[object, ...]) -> None:
            capture = _Capture()
            capture.token = current.set(capture)
            if should_capture():
                capture.tracker = AttentionDiagnosticsTracker()

        def end_forward(
            module: Module, _inputs: tuple[object, ...], output: object
        ) -> None:
            capture = current.get()
            # An earlier pre-hook can reject a nested call before begin_forward.
            # Its always-call hook then sees the still-executing outer capture.
            if capture is None or capture.in_forward:
                return
            current.reset(capture.token)
            tracker = capture.tracker
            if tracker is None or output is None:
                return
            tracker.record_forward_output(output)
            observation_recorder(module_name, module, tracker.observation)

        with ExitStack() as attachment:
            self.__observe_forward_scope(attachment, attention_module, current)
            subscriptions = self.__attach_stages(
                attachment, attention_module, adapter, current
            )
            before = attention_module.register_forward_pre_hook(
                begin_forward, prepend=True
            )
            attachment.callback(before.remove)
            # Even a failed projection or processor must restore its caller's capture.
            after = attention_module.register_forward_hook(
                end_forward, always_call=True
            )
            attachment.callback(after.remove)
            self._attachments.enter_context(attachment.pop_all())

        self._module_names.append(module_name)
        self._hooks.extend((before, after))
        self._subscription_count += subscriptions

    def detach(self) -> None:
        self._attachments.close()
        self._hooks.clear()
        self._module_names.clear()
        self._subscription_count = 0

    def __observe_forward_scope(
        self,
        attachment: ExitStack,
        attention_module: Module,
        current: ContextVar[_Capture | None],
    ) -> None:
        # A pre-hook can replace every argument, so identity cannot pair hooks.
        def enter(
            _args: tuple[object, ...], _kwargs: dict[str, object]
        ) -> _Capture | None:
            capture = current.get()
            if capture is None or capture.in_forward:
                return None
            capture.in_forward = True
            return capture

        def leave(call: object) -> None:
            if isinstance(call, _Capture):
                call.in_forward = False

        observer = AttentionMethodObserver(before_call=enter, on_exit=leave)
        remove = self._method_instrumentation.subscribe(
            attention_module, "forward", observer
        )
        attachment.callback(remove)

    def __attach_stages(
        self,
        attachment: ExitStack,
        attention_module: Module,
        adapter: AttentionMonitorAdapter,
        current: ContextVar[_Capture | None],
    ) -> int:
        subscriptions = 0
        projector = getattr(attention_module, "projector", None)
        if callable(getattr(projector, "compute_qkv_projections", None)):
            self.__observe_result(
                attachment,
                projector,
                "compute_qkv_projections",
                current,
                AttentionDiagnosticsTracker.record_projected_inputs,
            )
            subscriptions += 1

        processor = getattr(attention_module, "processor", None)
        if not callable(getattr(processor, "compute_attention", None)):
            return subscriptions

        self.__observe_processor_inputs(attachment, processor, current)
        return (
            subscriptions
            + 1
            + self.__observe_weight_stages(attachment, processor, adapter, current)
        )

    def __observe_processor_inputs(
        self,
        attachment: ExitStack,
        processor: object,
        current: ContextVar[_Capture | None],
    ) -> None:
        def capture_inputs(args: tuple[object, ...], kwargs: dict[str, object]) -> None:
            capture = current.get()
            if capture is not None and capture.tracker is not None:
                inputs = args[0] if args else kwargs.get("attention_inputs")
                capture.tracker.record_processor_inputs(inputs)

        remove = self._method_instrumentation.subscribe(
            processor,
            "compute_attention",
            AttentionMethodObserver(before_call=capture_inputs),
        )
        attachment.callback(remove)

    def __observe_weight_stages(
        self,
        attachment: ExitStack,
        processor: object,
        adapter: AttentionMonitorAdapter,
        current: ContextVar[_Capture | None],
    ) -> int:
        subscriptions = 0
        stages = (
            (
                adapter.raw_attention_logit_method_name,
                AttentionDiagnosticsTracker.record_raw_attention_logits,
            ),
            (
                adapter.normalized_attention_weight_method_name,
                AttentionDiagnosticsTracker.record_normalized_attention_weights,
            ),
            (
                adapter.exact_weight_method_name,
                AttentionDiagnosticsTracker.record_exact_attention_weights,
            ),
        )
        for method_name, record in stages:
            if method_name is not None:
                self.__observe_result(
                    attachment, processor, method_name, current, record
                )
                subscriptions += 1
        return subscriptions

    def __observe_result(
        self,
        attachment: ExitStack,
        owner: object,
        method_name: str,
        current: ContextVar[_Capture | None],
        record: Callable[[AttentionDiagnosticsTracker, object], None],
    ) -> None:
        def record_result(capture: object, result: object) -> None:
            if isinstance(capture, _Capture) and capture.tracker is not None:
                record(capture.tracker, result)

        observer = AttentionMethodObserver(
            before_call=lambda _args, _kwargs: current.get(),
            after_call=record_result,
        )
        remove = self._method_instrumentation.subscribe(owner, method_name, observer)
        attachment.callback(remove)
