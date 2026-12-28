from __future__ import annotations

import torch
from torch import Tensor

from emperor.nn import ForwardSchedule, TaskReadoutContext

from ._validation.session import TaskReadoutValidator
from .convergence import ContinuousHistory, ContinuousStabilityConfig
from .prediction import PredictionConfig
from .reference import ReferenceRun


class TaskReadout(TaskReadoutContext):
    """Expose the shared readout scope through the original stopping API."""

    _OPERATION = "Prediction stopping"


class StoppingSession:
    VALIDATOR = TaskReadoutValidator

    def __init__(
        self, config: PredictionConfig | ContinuousStabilityConfig | None
    ) -> None:
        self.reference = ReferenceRun.current.get()
        self.needs_final = self.reference is not None
        self.history = config.start() if config is not None else None
        self.readout = TaskReadout.require()
        self.valid = TaskReadout.spatial_mask.get()
        self.VALIDATOR.validate_stopping_policy(self.history, self.valid)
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
            self.VALIDATOR.validate_sample_count(prediction, rows)
            full = prediction.new_zeros((active.numel(), *prediction.shape[1:]))
            full.index_copy_(0, rows, prediction)
            if isinstance(self.history, ContinuousHistory):
                assert self.valid is not None
                ready = self.history.observe(full, self.valid)
            else:
                ready = self.history.observe(full)
            self.halted = self.halted | (eligible & ready)
        return self.halted.clone()
