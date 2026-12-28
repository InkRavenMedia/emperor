"""Isolate reference execution, including non-tensor state and training counters."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Generator
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
from torch import Tensor, nn

from emperor.config import ConfigBase
from emperor.nn import ForwardSchedule, Module
from emperor.supervision._validation.teacher import TeacherStateValidator

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    class _RandomState(Protocol):
        def fork_rng(
            self, *, devices: list[torch.device], device_type: str
        ) -> AbstractContextManager[None]: ...

    class _MagnitudeVector(Protocol):
        def tolist(self) -> list[float]: ...


class MovingAverage(nn.Module):
    """Checkpoint only averaged parameters. Snapshot other buffers from the live view."""

    VALIDATOR = TeacherStateValidator
    Update = tuple[tuple[Tensor, Tensor, bool], ...]

    def __init__(self, module: nn.Module, decay: float) -> None:
        super().__init__()
        self.decay = decay
        self.names = tuple(name for name, _ in module.named_parameters())
        for index, parameter in enumerate(module.parameters()):
            self.register_buffer(f"weight_{index}", parameter.detach().clone())

    def __pairs(
        self, module: nn.Module, role: str
    ) -> tuple[tuple[Tensor, nn.Parameter], ...]:
        live = tuple(module.named_parameters())
        weights = tuple(self.buffers(recurse=False))
        self.VALIDATOR.validate_layout(live, self.names, weights, role)
        return tuple(
            (weight, parameter)
            for weight, (_, parameter) in zip(weights, live, strict=True)
        )

    @torch.no_grad()
    def prepare(self, module: nn.Module | None, role: str) -> Update:
        """Check all endpoints without staging a second copy of the model."""
        self.VALIDATOR.validate_source(module, role)
        assert module is not None
        pairs = self.__pairs(module, role)
        extrema: dict[torch.device, dict[int, tuple[Tensor, ...]]] = {}
        for index, (weight, parameter) in enumerate(pairs):
            if weight.numel():
                extrema.setdefault(weight.device, {})[index] = (
                    *torch.aminmax(weight),
                    *torch.aminmax(parameter),
                )
        large: set[int] = set()
        for group in extrema.values():
            # One host transfer of scalar bounds per device, never per parameter.
            bounds = torch.stack([x for row in group.values() for x in row])
            largest = bounds.view(-1, 4).abs().amax(dim=1)
            magnitudes = cast("_MagnitudeVector", largest).tolist()
            self.VALIDATOR.validate_finite(magnitudes, role)
            for index, maximum in zip(group, magnitudes, strict=True):
                if maximum > torch.finfo(pairs[index][0].dtype).max / 2:
                    large.add(index)
        return tuple(
            (weight, parameter, i in large)
            for i, (weight, parameter) in enumerate(pairs)
        )

    @torch.no_grad()
    def commit(self, update: Update) -> None:
        for weight, parameter, large in update:
            if not large:
                weight.lerp_(parameter, 1 - self.decay)
                continue
            # Opposite finite extremes can overflow the difference in lerp.
            # Halve only affected coordinates so tiny neighbours never underflow.
            limit = torch.finfo(weight.dtype).max / 2
            extreme = (weight.abs() > limit) | (parameter.abs() > limit)
            scale = extreme.to(weight.dtype).add_(1)
            value = weight.div(scale).lerp_(parameter / scale, 1 - self.decay)
            torch.mul(value, scale, out=weight)

    def bindings(self, module: nn.Module) -> dict[int, nn.Parameter]:
        return {
            id(parameter): nn.Parameter(weight, requires_grad=False)
            for weight, parameter in self.__pairs(module, "reference")
        }


class Reference:
    IMMUTABLE = (
        type(None),
        bool,
        int,
        float,
        str,
        bytes,
        type,
        torch.dtype,
        torch.device,
    )
    CONTAINERS = (dict, list, set, OrderedDict)

    @staticmethod
    def __observer(callback: Any) -> bool:
        while isinstance(callback, partial):
            callback = callback.func
        origin = getattr(callback, "__module__", type(callback).__module__)
        return origin.startswith("emperor.") and (
            "._monitoring" in origin
            or ".monitoring." in origin
            or ".supervision._trace" in origin
        )

    @classmethod
    def __isolate_monitors(cls, child: nn.Module, memo: dict[int, Any]) -> None:
        # A replay never loads or saves a model. Copying these bound hooks
        # creates cycles that retain auxiliary graphs until the next GC.
        for name in (
            "_state_dict_hooks",
            "_state_dict_pre_hooks",
            "_load_state_dict_pre_hooks",
            "_load_state_dict_post_hooks",
        ):
            hooks = getattr(child, name, None)
            if hooks:
                memo[id(hooks)] = type(hooks)()
        for name in (
            "_forward_hooks",
            "_forward_pre_hooks",
            "_backward_pre_hooks",
            "_backward_hooks",
        ):
            hooks = getattr(child, name, None)
            if hooks and any(cls.__observer(callback) for callback in hooks.values()):
                memo[id(hooks)] = type(hooks)(
                    (key, callback)
                    for key, callback in hooks.items()
                    if not cls.__observer(callback)
                )
        observer = getattr(child, "diagnostic_observer", None)
        if observer is not None:
            memo[id(observer)] = None

    @classmethod
    def replica(
        cls,
        module: nn.Module,
        average: MovingAverage | None = None,
        *,
        observer: object | None = None,
    ) -> nn.Module:
        # functional_call alone leaves the original Python caches and route counters live.
        # Memoization preserves tied parameters and the student gradient path on local views.
        memo: dict[int, Any] = {
            id(parameter): parameter for parameter in module.parameters()
        }
        if average is not None:
            memo.update(average.bindings(module))
        if observer is not None:
            memo[id(observer)] = observer
        for buffer in module.buffers():
            memo[id(buffer)] = buffer.detach().clone()
        for child in module.modules():
            cls.__isolate_monitors(child, memo)
            builtin = type(child).__module__.startswith("emperor.")
            if builtin and isinstance(child, Module):
                # Plot history belongs exclusively to the outer training loop.
                memo[id(child.board)] = None
            # Embedding lookup with max_norm renormalizes the selected rows
            # in place even during a no-gradient reference pass.
            if (
                isinstance(child, (nn.Embedding, nn.EmbeddingBag))
                and child.max_norm is not None
            ):
                key = id(child.weight)
                memo[key] = memo[key].clone()
            attributes: dict[str, object] = vars(child)
            for value in attributes.values():
                kind = type(value)
                if kind in cls.IMMUTABLE:
                    continue
                if kind in cls.CONTAINERS and not value:
                    memo[id(value)] = kind()
                elif isinstance(value, Tensor) and id(value) not in memo:
                    memo[id(value)] = value.detach().clone()
                elif builtin and isinstance(value, ConfigBase):
                    # Emperor treats effective configuration as read-only during
                    # forward. The model's mutable runtime state is copied below.
                    memo[id(value)] = value
        return deepcopy(module, memo)

    @staticmethod
    @contextmanager
    def isolate(
        device: torch.device, *, gradients: bool
    ) -> Generator[None, None, None]:
        # fork_rng always saves the CPU stream. Save the active accelerator
        # explicitly too, without initializing unrelated devices.
        devices = [] if device.type == "cpu" else [device]
        with (
            cast("_RandomState", torch.random).fork_rng(
                devices=devices, device_type=device.type
            ),
            ForwardSchedule.preserve_updates(),
            torch.set_grad_enabled(gradients),
        ):
            yield
