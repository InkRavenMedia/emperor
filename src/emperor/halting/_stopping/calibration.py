from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import torch
from torch import Tensor

from .prediction import PredictionHistory
from .reference import ExitIdentity, ExitReference, ReferenceRun


@dataclass(frozen=True)
class SpikeCPConfig:
    target: float
    max_size: int
    interval: int = 1

    def __post_init__(self) -> None:
        if type(self.target) not in (int, float) or not 0 < self.target < 1:
            raise ValueError("Target must be strictly between zero and one.")
        if any(type(n) is not int or n < 1 for n in (self.max_size, self.interval)):
            raise ValueError(
                "Set size and checking interval must be positive integers."
            )

    def calibrate(
        self,
        identity: ExitIdentity,
        ids: tuple[str, ...],
        logits: Tensor,
        labels: Tensor,
    ) -> SpikeCalibration:
        log_p = identity.labeled(ids, logits, labels)
        if self.max_size > len(identity.classes):
            raise ValueError("Requested set size exceeds class count.")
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
    def __init__(self, calibration: SpikeCalibration, size: int) -> None:
        super().__init__(calibration.identity, size)
        self.calibration = calibration
        self.sets = torch.zeros(size, len(self.identity.classes), dtype=torch.bool)

    @torch.no_grad()
    def observe(self, logits: Tensor) -> Tensor:
        if self.step >= self.identity.cap or logits.shape != self.sets.shape:
            raise ValueError(
                "Invalid prediction shape or exhausted calibration schedule."
            )
        current = PredictionHistory.distribution(logits)
        return self._check(current)

    def _check(self, current: Tensor) -> Tensor:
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
        if not (active | self.depths.to(active.device).ne(0)).all():
            raise ValueError("Calibration requires complete non-escaping trajectories.")
        if self.step + 1 not in self.calibration.checkpoints:
            self.step += 1
            return self.depths.to(active.device).ne(0)
        logits = readout(
            hidden[active], padding[active] if padding is not None else None
        )
        if logits.shape != (int(active.sum()), self.sets.size(1)):
            raise ValueError("Class logits do not match the calibration.")
        full = logits.new_zeros(self.sets.shape)
        full[active] = logits
        return self.observe(full)


@dataclass(frozen=True)
class SpikeCalibration(ExitReference[SpikeRun]):
    policy: SpikeCPConfig
    checkpoints: tuple[int, ...]
    thresholds: tuple[float, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        expected = (
            *range(self.policy.interval, self.identity.cap, self.policy.interval),
            self.identity.cap,
        )
        if (
            self.checkpoints != expected
            or type(self.thresholds) is not tuple
            or len(self.thresholds) != len(expected)
        ):
            raise ValueError("Invalid calibration checkpoint grid.")
        if self.policy.max_size > len(self.identity.classes) or any(
            type(q) not in (int, float) or math.isnan(q) or q < 0
            for q in self.thresholds
        ):
            raise ValueError("Invalid calibrated thresholds or set size.")
        alpha = (1 - Fraction(str(self.policy.target))) / len(expected)
        if math.ceil((1 - alpha) * (len(self.ids) + 1)) > len(self.ids) and not all(
            math.isinf(q) for q in self.thresholds
        ):
            raise ValueError(
                "Insufficient calibration rows require infinite thresholds."
            )

    def _start(self, size: int) -> SpikeRun:
        return SpikeRun(self, size)
