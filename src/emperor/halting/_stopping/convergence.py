import math
from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.halting._base import HaltingStateBase
from emperor.layers import LayerState


@dataclass
class AccelerationState(HaltingStateBase):
    velocity: Tensor
    stable: Tensor
    valid: Tensor


@dataclass(frozen=True)
class AccelerationConfig:
    threshold: float

    def __post_init__(self) -> None:
        if (
            type(self.threshold) not in (int, float)
            or not math.isfinite(self.threshold)
            or self.threshold <= 0
        ):
            raise ValueError("Acceleration threshold must be positive and finite.")

    @staticmethod
    def validate_input(state: LayerState, training: bool) -> None:
        if (
            hasattr(state, "target_key_padding_mask")
            or getattr(state, "attention_mask", None) is not None
        ):
            raise ValueError(
                "Acceleration requires noncausal answers with fixed positions."
            )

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
        if (
            previous.shape != current.shape
            or current.ndim < 2
            or not current.is_floating_point()
            or not previous.is_floating_point()
            or previous.device != current.device
            or not current.size(-1)
        ):
            raise ValueError("Acceleration needs aligned floating states.")
        if valid is None:
            valid = torch.ones_like(current[..., 0], dtype=torch.bool)
        if valid.shape != current.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("Expected one Boolean validity flag per position.")
        if state is not None and (
            state.velocity.shape != current.shape or not torch.equal(state.valid, valid)
        ):
            raise ValueError("Acceleration requires fixed positions and masks.")
        dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
        velocity = (current.to(dtype) - previous.to(dtype)).masked_fill(
            ~valid.unsqueeze(-1), 0
        )
        if not velocity.isfinite().all():
            raise ValueError("Nonfinite state at a valid position.")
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
    distance_threshold: float = 0.001
    min_steps: int = 1

    def __post_init__(self) -> None:
        if (
            type(self.distance_threshold) not in (int, float)
            or not math.isfinite(self.distance_threshold)
            or self.distance_threshold <= 0
        ):
            raise ValueError("MSE threshold must be positive and finite.")
        if type(self.min_steps) is not int or self.min_steps < 1:
            raise ValueError("min_steps must be a positive integer.")

    def start(self) -> "ContinuousHistory":
        return ContinuousHistory(self)


class ContinuousHistory:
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
        if (
            values.ndim != 3
            or values.shape[:2] != valid.shape
            or valid.dtype != torch.bool
            or not values.is_floating_point()
            or not values.size(-1)
        ):
            raise ValueError(
                "Expected aligned [sample,position,component] predictions and Boolean mask."
            )
        if positions is not None and (
            positions.shape != valid.shape or positions.dtype != torch.long
        ):
            raise ValueError("Position IDs must match the validity mask.")
        current = values.masked_fill(~valid.unsqueeze(-1), 0)
        if not current.isfinite().all():
            raise ValueError("Nonfinite continuous prediction.")
        if values.dtype != torch.float64:
            current = current.float()
        ready = torch.zeros_like(valid.any(1))
        if self.previous is not None:
            if (
                current.shape != self.previous.shape
                or self.valid is None
                or not torch.equal(self.valid, valid)
                or (self.positions is None) != (positions is None)
                or (
                    self.positions is not None
                    and positions is not None
                    and not torch.equal(self.positions, positions)
                )
            ):
                raise ValueError("Continuous predictions must remain aligned.")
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
