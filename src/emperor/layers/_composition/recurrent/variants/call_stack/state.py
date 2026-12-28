from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import ClassVar, Self

import torch
from torch import Tensor

from emperor.layers._composition.recurrent.variants.standard import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState


@dataclass(frozen=True, kw_only=True)
class CallStackSnapshot:
    """Per-example stack storage, operation outcome and one-step return operand."""

    POP: ClassVar[int] = 0
    KEEP: ClassVar[int] = 1
    PUSH: ClassVar[int] = 2
    STOP: ClassVar[int] = 3

    frames: Tensor
    depth: Tensor
    returned: Tensor
    action: Tensor
    logits: Tensor
    steps: Tensor
    complete: Tensor
    capped: Tensor
    underflow: Tensor
    blocked_push: Tensor

    @classmethod
    def empty(cls, first: Tensor, valid: Tensor, capacity: int, pooled: bool) -> Self:
        batch, width = first.size(0), first.size(-1)
        shape = (width,) if pooled else first.shape[1:]
        depth = torch.zeros(batch, device=first.device, dtype=torch.long)
        flag = torch.zeros_like(depth, dtype=torch.bool)
        return cls(
            frames=first.new_zeros(batch, capacity + 1, *shape),
            depth=depth,
            returned=torch.zeros_like(first),
            action=torch.full_like(depth, -1),
            logits=first.new_zeros(batch, 4),
            steps=depth,
            complete=~valid.reshape(batch, -1).any(1),
            capped=flag,
            underflow=flag,
            blocked_push=flag,
        )

    @property
    def top(self) -> Tensor:
        rows = torch.arange(self.depth.numel(), device=self.depth.device)
        return self.frames[rows, self.depth]

    def operands(self, fixed: Tensor, valid: Tensor) -> Tensor:
        top = self.top
        if top.ndim < fixed.ndim:
            top = top.unsqueeze(1)
        return (fixed + top + self.returned).masked_fill(~valid.unsqueeze(-1), 0)

    def advance(
        self,
        action: Tensor,
        logits: Tensor,
        frame: Tensor | None,
        returned: Tensor,
        blocked_push: Tensor,
        final: bool,
    ) -> Self:
        active = ~self.complete
        push = active & (action == self.PUSH)
        pop = active & (action == self.POP)
        complete = self.complete | (action == self.STOP)
        depth = (self.depth + push.long() - pop.long()).clamp_min(0)
        frames = self.frames
        if frame is not None:
            rows = push.nonzero().flatten()
            # Functional writes keep every still-reachable parent differentiable.
            frames = frames.index_put((rows, depth[rows]), frame[rows])
        shape = (active.size(0),) + (1,) * (returned.ndim - 1)
        return replace(
            self,
            frames=frames,
            depth=depth,
            returned=torch.where(active.view(shape), returned, self.returned),
            action=torch.where(active, action, self.action),
            logits=torch.where(active[:, None], logits, self.logits),
            steps=self.steps + active.long(),
            complete=complete,
            capped=~complete & final,
            underflow=self.underflow | (pop & (self.depth == 0)),
            blocked_push=self.blocked_push | (active & blocked_push),
        )

    def detach(self) -> Self:
        return replace(
            self,
            frames=self.frames.detach(),
            returned=self.returned.detach(),
            logits=self.logits.detach(),
        )


@dataclass(kw_only=True)
class CallStackLayerState(LayerState):
    """Optional training actions, task write schedule and final stack diagnostics."""

    key_padding_mask: Tensor | None = None
    action_hints: Tensor | None = None
    write_mask: Tensor | None = None
    stack: CallStackSnapshot | None = field(default=None, repr=False)

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, CallStackLayerState):
            self.stack = context.stack


@dataclass(frozen=True, kw_only=True)
class CallStackState(StandardRecurrentState):
    stack: CallStackSnapshot
    valid: Tensor
    action_hints: Tensor | None
    write_mask: Tensor | None

    def detach(self) -> Self:
        return replace(super().detach(), stack=self.stack.detach())


@dataclass(kw_only=True)
class CallStackOutput(LayerState):
    stack: CallStackSnapshot
