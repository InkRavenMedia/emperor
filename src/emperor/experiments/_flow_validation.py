from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers import LayerState


class FlowReasoningObjectiveValidator:
    @staticmethod
    def validate_request(
        state: LayerState,
        targets: object,
        time: float,
        start_time: float | None,
        rollout_steps: int,
        maximum: int,
    ) -> None:
        import torch

        if isinstance(time, bool) or not isinstance(time, Real) or not 0 < time <= 1:
            raise ValueError("Supervision time must be in (0, 1].")
        if start_time is not None and (
            isinstance(start_time, bool)
            or not isinstance(start_time, Real)
            or not 0 <= start_time < time
        ):
            raise ValueError("start_time must be in [0, time).")
        if type(rollout_steps) is not int or not 0 <= rollout_steps < maximum:
            raise ValueError(
                "rollout_steps plus the supervision call must fit max_denoiser_calls."
            )
        if not rollout_steps and start_time is not None:
            raise ValueError("start_time requires a nonempty rollout.")
        if (
            not isinstance(targets, torch.Tensor)
            or targets.shape != state.hidden.shape[:-1]
            or targets.device != state.hidden.device
            or targets.dtype != torch.long
        ):
            raise ValueError(
                "Flow targets must be long IDs matching the problem sites and device."
            )

    @staticmethod
    def validate_targets(targets: Tensor, free: Tensor, classes: int) -> None:
        labels = targets[free]
        if not labels.numel():
            raise ValueError("At least one free answer must have a target.")
        if ((labels < 0) | (labels >= classes)).any():
            raise ValueError("Free answer targets must lie in the solution alphabet.")
