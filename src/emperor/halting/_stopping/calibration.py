from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import torch
from torch import Tensor

from ._validation.calibration import SpikeCalibrationValidator, SpikeRunValidator
from .prediction import PredictionHistory
from .reference import ExitIdentity, ExitReference, ReferenceRun


@dataclass(frozen=True)
class SpikeCPConfig:
    VALIDATOR = SpikeCalibrationValidator

    target: float
    max_size: int
    interval: int = 1

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_calibration_settings(self)

    def calibrate(
        self,
        identity: ExitIdentity,
        ids: tuple[str, ...],
        logits: Tensor,
        labels: Tensor,
    ) -> SpikeCalibration:
        log_p = identity.labeled(ids, logits, labels)
        self.VALIDATOR.validate_prediction_set_size(self.max_size, identity)
        checkpoints = (*range(self.interval, identity.cap, self.interval), identity.cap)
        scores = -log_p.gather(
            -1, labels[:, None, None].expand(-1, identity.cap, 1)
        ).squeeze(-1)
        alpha = (1 - Fraction(str(self.target))) / len(checkpoints)
        rank = math.ceil((1 - alpha) * (len(ids) + 1))
        if rank > len(ids):
            thresholds = (math.inf,) * len(checkpoints)
        else:
            quantiles = scores.kthvalue(rank, dim=0).values
            thresholds = tuple(quantiles[step - 1].item() for step in checkpoints)
        return SpikeCalibration(identity, ids, self, checkpoints, thresholds)


class SpikeRun(ReferenceRun):
    VALIDATOR = SpikeRunValidator

    def __init__(self, calibration: SpikeCalibration, size: int) -> None:
        super().__init__(calibration.identity, size)
        self.calibration = calibration
        self.sets = torch.zeros(size, len(self.identity.classes), dtype=torch.bool)

    @torch.no_grad()
    def observe(self, logits: Tensor) -> Tensor:
        self.VALIDATOR.validate_observation(self, logits)
        current = PredictionHistory.distribution(logits)
        return self._record_exits(current)

    def _record_exits(self, current: Tensor) -> Tensor:
        self.step += 1
        self.depths = self.depths.to(current.device)
        if self.step in self.calibration.checkpoints:
            index = self.calibration.checkpoints.index(self.step)
            members = -current <= self.calibration.thresholds[index]
            stop = (self.depths == 0) & (
                (members.sum(1) <= self.calibration.policy.max_size)
                | (self.step == self.identity.cap)
            )
            self.sets = torch.where(
                stop[:, None], members, self.sets.to(current.device)
            )
            self.depths = self.depths.masked_fill(stop, self.step)
        return self.depths > 0

    def update(
        self,
        hidden: Tensor,
        active: Tensor,
        padding: Tensor | None,
        readout: Callable[[Tensor, Tensor | None], Tensor],
    ) -> Tensor:
        self.VALIDATOR.validate_active_trajectories(active, self.depths)
        if self.step + 1 not in self.calibration.checkpoints:
            self.step += 1
            return self.depths.to(active.device).ne(0)
        logits = readout(
            hidden[active], padding[active] if padding is not None else None
        )
        self.VALIDATOR.validate_class_logits(logits, active, self.sets)
        full = logits.new_zeros(self.sets.shape)
        full[active] = logits
        return self.observe(full)


@dataclass(frozen=True)
class SpikeCalibration(ExitReference[SpikeRun]):
    VALIDATOR = SpikeCalibrationValidator

    policy: SpikeCPConfig
    checkpoints: tuple[int, ...]
    thresholds: tuple[float, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        self.VALIDATOR.validate_calibration_grid(self)

    def _start(self, size: int) -> SpikeRun:
        return SpikeRun(self, size)
