from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .prediction import StoppingThresholdValidationMixin

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers import LayerState

    from ..convergence import AccelerationState


class AccelerationValidator(StoppingThresholdValidationMixin):
    @staticmethod
    def validate_input(state: LayerState, training: bool) -> None:
        if (
            hasattr(state, "target_key_padding_mask")
            or getattr(state, "attention_mask", None) is not None
        ):
            raise ValueError(
                "Acceleration requires noncausal answers with fixed positions."
            )

    @staticmethod
    def validate_aligned_states(previous: Tensor, current: Tensor) -> None:
        if (
            previous.shape != current.shape
            or current.ndim < 2
            or not current.is_floating_point()
            or not previous.is_floating_point()
            or previous.device != current.device
            or not current.size(-1)
        ):
            raise ValueError("Acceleration needs aligned floating states.")

    @staticmethod
    def validate_acceleration_positions(
        state: AccelerationState | None, current: Tensor, valid: Tensor
    ) -> None:
        if valid.shape != current.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("Expected one Boolean validity flag per position.")
        if state is not None and (
            state.velocity.shape != current.shape or not torch.equal(state.valid, valid)
        ):
            raise ValueError("Acceleration requires fixed positions and masks.")

    @staticmethod
    def validate_finite_velocity(velocity: Tensor) -> None:
        if not velocity.isfinite().all():
            raise ValueError("Nonfinite state at a valid position.")


class ContinuousStabilityValidator(StoppingThresholdValidationMixin):
    @staticmethod
    def validate_continuous_predictions(
        values: Tensor, valid: Tensor, positions: Tensor | None
    ) -> None:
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

    @staticmethod
    def validate_finite_predictions(current: Tensor) -> None:
        if not current.isfinite().all():
            raise ValueError("Nonfinite continuous prediction.")

    @staticmethod
    def validate_history_alignment(
        current: Tensor,
        valid: Tensor,
        positions: Tensor | None,
        previous: Tensor,
        previous_valid: Tensor | None,
        previous_positions: Tensor | None,
    ) -> None:
        if (
            current.shape != previous.shape
            or previous_valid is None
            or not torch.equal(previous_valid, valid)
            or (previous_positions is None) != (positions is None)
            or (
                previous_positions is not None
                and positions is not None
                and not torch.equal(previous_positions, positions)
            )
        ):
            raise ValueError("Continuous predictions must remain aligned.")
