from __future__ import annotations

from typing import TYPE_CHECKING

from ..convergence import ContinuousHistory

if TYPE_CHECKING:
    from torch import Tensor


class TaskReadoutValidator:
    @staticmethod
    def validate_readout_binding(binding: object) -> None:
        if binding is None:
            raise ValueError("Prediction stopping requires a bound task readout.")

    @staticmethod
    def validate_stopping_policy(history: object, valid: Tensor | None) -> None:
        if isinstance(history, ContinuousHistory) != (valid is not None):
            raise ValueError("Stopping policy does not match the task readout.")

    @staticmethod
    def validate_sample_count(prediction: Tensor, rows: Tensor) -> None:
        if prediction.size(0) != rows.numel():
            raise ValueError("Task readout must preserve samples.")
