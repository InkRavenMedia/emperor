from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

from .reference import ExitReferenceValidator, ReferenceRunValidator

if TYPE_CHECKING:
    from torch import Tensor

    from ..calibration import SpikeCalibration, SpikeCPConfig, SpikeRun
    from ..reference import ExitIdentity


class SpikeCalibrationValidator(ExitReferenceValidator):
    @staticmethod
    def validate_calibration_settings(config: SpikeCPConfig) -> None:
        if type(config.target) not in (int, float) or not 0 < config.target < 1:
            raise ValueError("Target must be strictly between zero and one.")
        if any(type(n) is not int or n < 1 for n in (config.max_size, config.interval)):
            raise ValueError(
                "Set size and checking interval must be positive integers."
            )

    @staticmethod
    def validate_prediction_set_size(max_size: int, identity: ExitIdentity) -> None:
        if max_size > len(identity.classes):
            raise ValueError("Requested set size exceeds class count.")

    @staticmethod
    def validate_calibration_grid(calibration: SpikeCalibration) -> None:
        expected = (
            *range(
                calibration.policy.interval,
                calibration.identity.cap,
                calibration.policy.interval,
            ),
            calibration.identity.cap,
        )
        if (
            calibration.checkpoints != expected
            or type(calibration.thresholds) is not tuple
            or len(calibration.thresholds) != len(expected)
        ):
            raise ValueError("Invalid calibration checkpoint grid.")
        if calibration.policy.max_size > len(calibration.identity.classes) or any(
            type(q) not in (int, float) or math.isnan(q) or q < 0
            for q in calibration.thresholds
        ):
            raise ValueError("Invalid calibrated thresholds or set size.")
        alpha = (1 - Fraction(str(calibration.policy.target))) / len(expected)
        if math.ceil((1 - alpha) * (len(calibration.ids) + 1)) > len(
            calibration.ids
        ) and not all(math.isinf(q) for q in calibration.thresholds):
            raise ValueError(
                "Insufficient calibration rows require infinite thresholds."
            )


class SpikeRunValidator(ReferenceRunValidator):
    @staticmethod
    def validate_observation(run: SpikeRun, logits: Tensor) -> None:
        if run.step >= run.identity.cap or logits.shape != run.sets.shape:
            raise ValueError(
                "Invalid prediction shape or exhausted calibration schedule."
            )

    @staticmethod
    def validate_active_trajectories(active: Tensor, depths: Tensor) -> None:
        if not (active | depths.to(active.device).ne(0)).all():
            raise ValueError("Calibration requires complete non-escaping trajectories.")

    @staticmethod
    def validate_class_logits(logits: Tensor, active: Tensor, sets: Tensor) -> None:
        if logits.shape != (int(active.sum()), sets.size(1)):
            raise ValueError("Class logits do not match the calibration.")
