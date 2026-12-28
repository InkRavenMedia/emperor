# pyright: reportPrivateUsage=false

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from emperor.layers._composition.recurrent.validation.runtime import (
    RecurrentRuntimeValidator,
)
from emperor.nn import ForwardSchedule

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from emperor.layers._state import LayerState


@dataclass(frozen=True)
class _BufferSnapshot:
    buffer: Tensor
    value: Tensor

    def restore(self) -> None:
        if self.matches_saved_bytes():
            return
        with torch.no_grad():
            if self.buffer.shape != self.value.shape:
                self.buffer.resize_(self.value.shape)
            self.buffer.copy_(self.value)

    def matches_saved_bytes(self) -> bool:
        if (
            self.buffer.layout != torch.strided
            or self.buffer.is_quantized
            or self.buffer.device.type == "meta"
            or self.buffer.shape != self.value.shape
        ):
            return False
        current_value = self.buffer.detach().resolve_conj().resolve_neg()
        current_bytes = current_value.reshape(-1).contiguous().view(torch.uint8)
        saved_bytes = self.value.reshape(-1).contiguous().view(torch.uint8)
        return torch.equal(current_bytes, saved_bytes)


@dataclass(frozen=True)
class _NamedBufferSnapshot:
    name: str
    snapshot: _BufferSnapshot | None


@dataclass(frozen=True)
class _ModuleBufferSnapshot:
    module: nn.Module
    buffers: tuple[_NamedBufferSnapshot, ...]
    non_persistent_buffer_names: frozenset[str]

    @classmethod
    def capture(cls, module: nn.Module) -> _ModuleBufferSnapshot:
        buffers: list[_NamedBufferSnapshot] = []
        for name, buffer in module._buffers.items():
            buffer_snapshot = (
                None
                if buffer is None
                else _BufferSnapshot(buffer, buffer.detach().clone())
            )
            buffers.append(_NamedBufferSnapshot(name, buffer_snapshot))
        return cls(
            module, tuple(buffers), frozenset(module._non_persistent_buffers_set)
        )

    def unchanged(self) -> bool:
        if tuple(self.module._buffers) != tuple(saved.name for saved in self.buffers):
            return False
        for saved in self.buffers:
            current = self.module._buffers[saved.name]
            snapshot = saved.snapshot
            if snapshot is None:
                if current is not None:
                    return False
            elif current is not snapshot.buffer or not snapshot.matches_saved_bytes():
                return False
        return True

    def restore(self) -> None:
        self.module._buffers.clear()
        self.module._non_persistent_buffers_set.clear()
        self.module._non_persistent_buffers_set.update(self.non_persistent_buffer_names)
        for named_buffer in self.buffers:
            snapshot = named_buffer.snapshot
            if snapshot is None:
                self.module._buffers[named_buffer.name] = None
            else:
                snapshot.restore()
                self.module._buffers[named_buffer.name] = snapshot.buffer


@dataclass(frozen=True)
class _RecurrentRuntimeStateSnapshot:
    module_buffers: tuple[_ModuleBufferSnapshot, ...]
    cpu_rng_state: Tensor
    cuda_rng_states: tuple[Tensor, ...] | None

    @classmethod
    def capture(
        cls, recurrent_module: nn.Module | Iterable[nn.Module]
    ) -> _RecurrentRuntimeStateSnapshot:
        modules = (
            recurrent_module.modules()
            if isinstance(recurrent_module, nn.Module)
            else recurrent_module
        )
        return cls(
            module_buffers=tuple(
                _ModuleBufferSnapshot.capture(module) for module in modules
            ),
            cpu_rng_state=torch.get_rng_state(),
            cuda_rng_states=(
                tuple(torch.cuda.get_rng_state_all())
                if torch.cuda.is_initialized()
                else None
            ),
        )

    def unchanged(self) -> bool:
        if not torch.equal(self.cpu_rng_state, torch.get_rng_state()):
            return False
        if self.cuda_rng_states is not None:
            current = torch.cuda.get_rng_state_all()
            if any(
                not torch.equal(old, new)
                for old, new in zip(self.cuda_rng_states, current, strict=True)
            ):
                return False
        return all(snapshot.unchanged() for snapshot in self.module_buffers)

    def restore(self) -> None:
        for module_buffers in self.module_buffers:
            module_buffers.restore()
        torch.set_rng_state(self.cpu_rng_state)
        if self.cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(list(self.cuda_rng_states))


class RecurrentRuntimeStateGuard:
    VALIDATOR = RecurrentRuntimeValidator

    @classmethod
    @contextmanager
    def repeatable_map(cls, module: nn.Module) -> Generator[None, None, None]:
        # The enclosing handoff restores the snapshot on any violation.
        before = _RecurrentRuntimeStateSnapshot.capture(module)
        yield
        cls.VALIDATOR.validate_repeatable_map(before.unchanged())

    @classmethod
    @contextmanager
    def preserve_transition_context(
        cls, state: LayerState
    ) -> Generator[None, None, None]:
        # State copies borrow masks and other tensor context (e.g. encoder
        # output). Detect writes even when a block raises before returning.
        borrowed = {
            name: _BufferSnapshot(value, value.detach().clone())
            for name in state.__dataclass_fields__
            if name not in ("hidden", "loss")
            and isinstance(value := getattr(state, name, None), Tensor)
        }
        try:
            yield
            cls.VALIDATOR.validate_borrowed_context(borrowed)
        except BaseException:
            for saved in borrowed.values():
                saved.restore()
            raise

    @contextmanager
    def isolate_reference_forward(
        self, module: nn.Module | Iterable[nn.Module]
    ) -> Generator[None, None, None]:
        children = module.modules() if isinstance(module, nn.Module) else module
        registries = tuple(
            (child, child._buffers, child._non_persistent_buffers_set)
            for child in children
        )
        buffer_copies: dict[int, Tensor] = {}

        cuda_devices = (
            list(range(torch.cuda.device_count()))
            if torch.cuda.is_initialized()
            else []
        )
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                for child, buffers, non_persistent in registries:
                    child._buffers = {
                        name: self.__clone_buffer(buffer, buffer_copies)
                        for name, buffer in buffers.items()
                    }
                    child._non_persistent_buffers_set = non_persistent.copy()
                yield
        finally:
            for child, buffers, non_persistent in registries:
                child._buffers = buffers
                child._non_persistent_buffers_set = non_persistent

    @staticmethod
    def __clone_buffer(
        buffer: Tensor | None, buffer_copies: dict[int, Tensor]
    ) -> Tensor | None:
        if buffer is None:
            return None
        buffer_id = id(buffer)
        if buffer_id not in buffer_copies:
            buffer_copies[buffer_id] = buffer.detach().clone()
        return buffer_copies[buffer_id]

    @contextmanager
    def isolate_provisional_branch(
        self,
        recurrent_module: nn.Module | Iterable[nn.Module],
    ) -> Generator[None, None, None]:
        # A saved tensor can outlive the provisional forward. Restoring a
        # modified buffer in place would invalidate that branch's backward.
        with (
            ForwardSchedule.preserve_updates(),
            self.isolate_reference_forward(recurrent_module),
        ):
            yield

    @contextmanager
    def rollback_handoff_on_failure(
        self,
        recurrent_module: nn.Module | Iterable[nn.Module],
    ) -> Generator[None, None, None]:
        runtime_state_snapshot = _RecurrentRuntimeStateSnapshot.capture(
            recurrent_module
        )
        try:
            with ForwardSchedule.preserve_updates(commit_on_success=True):
                yield
        except BaseException:
            runtime_state_snapshot.restore()
            raise
