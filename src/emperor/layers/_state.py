from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, cast, overload

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

    from emperor.halting import HaltingStateBase
    from emperor.layers._composition.residual.base import ResidualState


@dataclass
class LayerState:
    hidden: Tensor
    loss: Tensor | None = None
    halting_state: HaltingStateBase | None = None
    residual_state: ResidualState | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )

    __loss_recorder: ClassVar[
        ContextVar[tuple[Module, Callable[[Tensor | None], None]] | None]
    ] = ContextVar("tensor_module_loss_recorder", default=None)

    @staticmethod
    @overload
    def sum_losses(first: Tensor, /, *others: Tensor | None) -> Tensor: ...

    @staticmethod
    @overload
    def sum_losses(*losses: Tensor | None) -> Tensor | None: ...

    @staticmethod
    def sum_losses(*losses: Tensor | None) -> Tensor | None:
        present = [loss for loss in losses if loss is not None]
        if present:
            return sum(present[1:], present[0])
        return None

    @staticmethod
    def raw_module_loss(module: Module) -> Tensor | None:
        get_loss = getattr(module, "get_auxiliary_loss", None)
        if not callable(get_loss):
            return None
        return cast("Tensor | None", get_loss())

    @staticmethod
    def reduce_auxiliary_loss(loss: Tensor) -> Tensor:
        return loss if loss.dim() == 0 else loss.mean()

    @classmethod
    def module_loss(cls, module: Module) -> Tensor | None:
        loss = cls.raw_module_loss(module)
        return None if loss is None else cls.reduce_auxiliary_loss(loss)

    @staticmethod
    def run_tensor_module(
        module: Module,
        inputs: Tensor,
        *,
        forward: Callable[[Tensor], Tensor] | None = None,
    ) -> LayerState:
        if forward is None:
            forward = module
        losses: list[Tensor | None] = []
        token = LayerState.__loss_recorder.set((module, losses.append))
        try:
            hidden = forward(inputs)
        finally:
            LayerState.__loss_recorder.reset(token)
        losses.append(LayerState.module_loss(module))
        return LayerState(hidden=hidden, loss=LayerState.sum_losses(*losses))

    @staticmethod
    def loss_recorder(module: Module) -> Callable[[Tensor | None], None] | None:
        active = LayerState.__loss_recorder.get()
        if active is not None and active[0] is module:
            return active[1]
        return None

    def tensor_output(self, module: Module) -> Tensor:
        record_loss = self.loss_recorder(module)
        if record_loss is not None:
            record_loss(self.loss)
        return self.hidden

    def validate_recurrent_shape(self, previous_hidden: Tensor) -> None:
        if self.hidden.shape != previous_hidden.shape:
            raise ValueError(
                "recurrent block must preserve hidden shape, got candidate "
                f"shape {tuple(self.hidden.shape)} and previous shape {tuple(previous_hidden.shape)}"
            )

    def validate_recurrent_context(self, output: LayerState) -> None:
        """Check a transition against the state that supplied its context."""
        if not isinstance(output, type(self)):
            raise TypeError(
                f"Expected {type(self).__name__} to preserve recurrent context, "
                f"got {type(output).__name__}."
            )
        self._validate_recurrent_masks(output)

    def _validate_recurrent_masks(self, output: LayerState) -> None:
        for name in self.__dataclass_fields__:
            if not name.endswith("_mask"):
                continue
            previous = getattr(self, name)
            current = getattr(output, name)
            if previous is current:
                continue
            from torch import Tensor

            if not (
                isinstance(previous, Tensor)
                and isinstance(current, Tensor)
                and previous.device == current.device
                and previous.dtype == current.dtype
                and previous.equal(current)
            ):
                raise ValueError(f"Recurrent transition must preserve {name}.")

    def align_recurrent_hidden(
        self,
        hidden: Tensor,
        *,
        initial: Tensor | None = None,
        source_state: LayerState | None = None,
    ) -> Tensor:
        self.validate_recurrent_shape(hidden)
        return hidden

    def commit_recurrent_output(self, output_state: LayerState) -> LayerState:
        self.hidden = output_state.hidden
        self.loss = output_state.loss
        self.commit_recurrent_context(output_state)
        return self

    def commit_recurrent_context(self, context: LayerState) -> None:
        pass

    def detach_recurrent_context(self) -> LayerState:
        return self

    def select_recurrent_tokens(self, selected: LayerState) -> LayerState:
        return selected

    def merge_recurrent_tokens(
        self, selected: LayerState, hidden: Tensor
    ) -> LayerState:
        return replace(self, hidden=hidden, loss=selected.loss)

    @contextmanager
    def scoped_residual_state(
        self, replacement: ResidualState | None
    ) -> Iterator[None]:
        enclosing_residual_state = self.residual_state
        self.residual_state = replacement
        try:
            yield
        finally:
            self.residual_state = enclosing_residual_state


@dataclass(kw_only=True)
class _MaskedInputLayerState(LayerState):
    input_mask: Tensor
