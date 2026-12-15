from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor

from emperor.nn import ForwardSchedule

from .convergence import ContinuousHistory, ContinuousStabilityConfig
from .prediction import PredictionConfig
from .reference import ReferenceRun

_Readout = Callable[[Tensor, Tensor | None], Tensor]


class TaskReadout:
    spatial_mask: ContextVar[Tensor | None] = ContextVar(
        "emperor_spatial_mask", default=None
    )
    _current: ContextVar[_Readout | None] = ContextVar(
        "emperor_task_readout", default=None
    )

    @classmethod
    @contextmanager
    def bind(
        cls, readout: _Readout, mask: Tensor | None = None
    ) -> Generator[None, None, None]:
        token = cls._current.set(readout)
        mask_token = cls.spatial_mask.set(mask)
        try:
            yield
        finally:
            cls._current.reset(token)
            cls.spatial_mask.reset(mask_token)

    @classmethod
    def require(cls) -> _Readout:
        readout = cls._current.get()
        if readout is None:
            raise ValueError("Prediction stopping requires a bound task readout.")
        return readout


class StoppingSession:
    def __init__(
        self, config: PredictionConfig | ContinuousStabilityConfig | None
    ) -> None:
        self.reference = ReferenceRun.current.get()
        self.needs_final = self.reference is not None
        self.history = config.start() if config is not None else None
        self.readout = TaskReadout.require()
        self.valid = TaskReadout.spatial_mask.get()
        if isinstance(self.history, ContinuousHistory) != (self.valid is not None):
            raise ValueError("Stopping policy does not match the task readout.")
        self.halted: Tensor | None = None

    @classmethod
    def create(
        cls, config: PredictionConfig | ContinuousStabilityConfig | None, training: bool
    ) -> StoppingSession | None:
        if training or (config is None and ReferenceRun.current.get() is None):
            return None
        return cls(config)

    @torch.no_grad()
    def update(
        self, hidden: Tensor, active: Tensor, padding: Tensor | None = None
    ) -> Tensor:
        if self.reference is not None:
            with ForwardSchedule.freeze():
                self.halted = self.reference.update(
                    hidden, active, padding, self.readout
                )
            return self.halted.clone()
        assert self.history is not None
        if self.halted is None:
            self.halted = torch.zeros_like(active)
        eligible = active & ~self.halted
        if padding is not None:
            eligible = eligible & ~padding.all(1)
        rows = eligible.nonzero().flatten()
        if rows.numel():
            with ForwardSchedule.freeze():
                prediction = self.readout(
                    hidden.index_select(0, rows),
                    None if padding is None else padding.index_select(0, rows),
                )
            if prediction.size(0) != rows.numel():
                raise ValueError("Task readout must preserve samples.")
            full = prediction.new_zeros((active.numel(), *prediction.shape[1:]))
            full.index_copy_(0, rows, prediction)
            if isinstance(self.history, ContinuousHistory):
                assert self.valid is not None
                ready = self.history.observe(full, self.valid)
            else:
                ready = self.history.observe(full)
            self.halted = self.halted | (eligible & ready)
        return self.halted.clone()
