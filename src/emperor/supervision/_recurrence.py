"""Dynamic branch identity for committed answers in an encoder forward."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor, nn

    from emperor.supervision._layout import ProjectionLayout


@dataclass(frozen=True)
class DepthBranch:
    index: int = 0
    weight: float = 1.0
    tracked: bool = True

    def split(self, *, target: bool, weight: float) -> DepthBranch:
        # Distinguish handoffs nested in an enclosing recurrent block.
        return DepthBranch(
            self.index * 2 + 1 + int(target), self.weight * weight, self.tracked
        )


class RecurrentObservation:
    """Assign one computation to its actual source and target trajectories."""

    def __init__(self) -> None:
        self.active: Tensor | None = None
        self.answers: tuple[int, ...] = ()
        self.branches: tuple[DepthBranch, ...] = (DepthBranch(),)
        self._source: tuple[DepthBranch, ...] = ()
        self._target: tuple[DepthBranch, ...] = ()
        self.before: (
            Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], Any] | None
        ) = None
        self.after: (
            Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], Any] | None
        ) = None

    @staticmethod
    def task_state(state: Any, packed: Tensor, ordinary: Tensor) -> Any:
        from emperor.supervision._packing import Batch

        axis = int(packed.shape[0] == ordinary.shape[0])
        return Batch.take(state, packed.size(axis), slice(0, ordinary.size(axis)), axis)

    def exclude_halted(
        self, halted: Tensor | None, layout: ProjectionLayout | None
    ) -> None:
        if halted is not None:
            active = ~halted
            if active.ndim == 1:
                active = active.unsqueeze(1)
            if layout is not None and active.ndim == 2 and active.shape[1] == 1:
                active = layout.aligned(active).squeeze(-1)
            self.active = active if self.active is None else self.active & active

    @contextmanager
    def advancing(
        self, answer: int, halted: Tensor | None, layout: ProjectionLayout | None
    ) -> Generator[None, None, None]:
        """A newly halted position still contributes its last update."""
        previous = self.active
        self.exclude_halted(halted, layout)
        self.answers += (answer,)
        try:
            yield
        finally:
            self.answers = self.answers[:-1]
            self.active = previous

    @contextmanager
    def handoff(self, weight: float) -> Generator[None, None, None]:
        previous = self.branches, self._source, self._target, self.answers
        self._source = tuple(
            branch.split(target=False, weight=1 - weight)
            for branch in self.branches
            if weight < 1
        )
        self._target = tuple(
            branch.split(target=True, weight=weight)
            for branch in self.branches
            if weight > 0
        )
        self.branches = self._source + self._target
        try:
            yield
        finally:
            # A failure during the shared update can precede commit_source.
            self.branches, self._source, self._target, self.answers = previous

    def begin_shared(
        self, step: nn.Module, state: Any, tracks_gradients: bool, *, answer: int
    ) -> Any:
        # compute_output is shared between branches and bypasses module hooks.
        # The longer trajectory explicitly detaches this update.
        self.branches = self._source + tuple(
            replace(branch, tracked=False) for branch in self._target
        )
        self.answers += (answer,)
        if self.before is not None:
            packed = self.before(step, (state, tracks_gradients, False), {})
            if packed is not None:
                return packed[0][0]
        return state

    def commit_source(
        self, step: nn.Module, state: Any, tracks_gradients: bool, output: Any
    ) -> Any:
        if self.after is not None:
            observed = self.after(step, (state, tracks_gradients, False), {}, output)
            if observed is not None:
                output = observed
        self.answers = self.answers[:-1]
        self.branches = self._source
        return output

    def continue_target(self) -> None:
        self.branches = self._target

    def release(self) -> None:
        self.before = None
        self.after = None
