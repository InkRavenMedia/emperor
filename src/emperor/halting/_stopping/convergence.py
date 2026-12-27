import math
from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.halting._base import HaltingStateBase
from emperor.layers import LayerState

from ._validation.convergence import AccelerationValidator, ContinuousStabilityValidator


@dataclass
class AccelerationState(HaltingStateBase):
    velocity: Tensor
    stable: Tensor
    valid: Tensor


@dataclass(frozen=True)
class AccelerationConfig:
    VALIDATOR = AccelerationValidator

    threshold: float

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_positive_threshold(self.threshold, "Acceleration")

    @classmethod
    def validate_input(cls, state: LayerState, training: bool) -> None:
        cls.VALIDATOR.validate_input(state, training)

    def check_answer(
        self,
        state: HaltingStateBase | None,
        previous: Tensor,
        output: LayerState,
        final_step: bool,
    ) -> tuple[AccelerationState, Tensor]:
        assert state is None or isinstance(state, AccelerationState)
        padding = getattr(output, "key_padding_mask", None)
        valid = None
        if padding is not None:
            valid = ~padding if padding.dtype == torch.bool else ~padding.isneginf()
        updated = self.advance(state, previous, output.hidden, valid)
        assert updated.halt_mask is not None
        halted = updated.halt_mask.reshape((-1,) + (1,) * (previous.ndim - 1))
        updated.output_hidden = torch.where(halted, previous, output.hidden)
        return updated, updated.output_hidden

    @torch.no_grad()
    def advance(
        self,
        state: AccelerationState | None,
        previous: Tensor,
        current: Tensor,
        valid: Tensor | None = None,
    ) -> AccelerationState:
        self.VALIDATOR.validate_aligned_states(previous, current)
        if valid is None:
            valid = torch.ones_like(current[..., 0], dtype=torch.bool)
        self.VALIDATOR.validate_acceleration_positions(state, current, valid)
        dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
        velocity = (current.to(dtype) - previous.to(dtype)).masked_fill(
            ~valid.unsqueeze(-1), 0
        )
        self.VALIDATOR.validate_finite_velocity(velocity)
        stable = torch.zeros_like(valid)
        ready = torch.zeros_like(valid)
        if state is not None:
            stable = (velocity - state.velocity).square().sum(
                -1
            ).sqrt() < self.threshold
            ready = stable & state.stable
        result = AccelerationState(velocity, stable, valid.clone())
        row_valid = valid.reshape(valid.size(0), math.prod(valid.shape[1:]))
        completed = (ready | ~valid).reshape_as(row_valid).all(1) & row_valid.any(1)
        if state is not None and state.halt_mask is not None:
            completed = completed | state.halt_mask
        result.halt_mask = completed
        return result


@dataclass(frozen=True)
class ContinuousStabilityConfig:
    VALIDATOR = ContinuousStabilityValidator

    distance_threshold: float = 0.001
    min_steps: int = 1

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_positive_threshold(self.distance_threshold, "MSE")
        self.VALIDATOR.validate_minimum_steps(self.min_steps)

    def start(self) -> "ContinuousHistory":
        return ContinuousHistory(self)


class ContinuousHistory:
    VALIDATOR = ContinuousStabilityValidator

    def __init__(self, policy: ContinuousStabilityConfig) -> None:
        self.policy = policy
        self.step = 0
        self.previous: Tensor | None = None
        self.positions: Tensor | None = None
        self.valid: Tensor | None = None

    @torch.no_grad()
    def observe(
        self, values: Tensor, valid: Tensor, positions: Tensor | None = None
    ) -> Tensor:
        self.VALIDATOR.validate_continuous_predictions(values, valid, positions)
        current = values.masked_fill(~valid.unsqueeze(-1), 0)
        self.VALIDATOR.validate_finite_predictions(current)
        if values.dtype != torch.float64:
            current = current.float()
        ready = torch.zeros_like(valid.any(1))
        if self.previous is not None:
            self.VALIDATOR.validate_history_alignment(
                current, valid, positions, self.previous, self.valid, self.positions
            )
            error = (current - self.previous).square().mean(-1).sum(1)
            count = valid.sum(1)
            ready = (count > 0) & (
                error / count.clamp_min(1) < self.policy.distance_threshold
            )
        self.step += 1
        self.previous = current
        self.valid = valid.clone()
        self.positions = positions.clone() if positions is not None else None
        return ready & (self.step >= self.policy.min_steps)
