"""Shape and domain contracts shared by the supervision objectives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.supervision._base import Comparison
    from emperor.supervision._context import Event


class ComparisonValidator:
    @staticmethod
    def validate_support(batch: Comparison) -> None:
        if batch.valid.dtype != torch.bool or batch.valid.shape != batch.weights.shape:
            raise ValueError(
                "Token supervision needs one boolean validity flag per weight."
            )
        if (
            batch.valid.device != batch.student.device
            or batch.weights.device != batch.student.device
        ):
            raise ValueError("Token masks must be on the student device.")
        if not (batch.weights.isfinite() & (batch.weights >= 0)).all():
            raise ValueError(
                "Token supervision weights must be finite and nonnegative."
            )

    @classmethod
    def validate_vectors(cls, batch: Comparison) -> None:
        if batch.target is None or batch.student.shape != batch.target.shape:
            raise ValueError("Supervision requires aligned student and target vectors.")
        if batch.student.ndim != 3 or batch.student.shape[:2] != batch.weights.shape:
            raise ValueError(
                "Expected batch, positions, features with one weight per position."
            )
        cls.validate_support(batch)
        if batch.target.device != batch.student.device:
            raise ValueError("Expected student and target vectors on the same device.")

    @staticmethod
    def validate_representation(
        width: int, configured: int | None, normalize: bool | None
    ) -> None:
        if configured is not None and width != configured:
            raise ValueError(
                f"Expected representation width {configured}, got {width}."
            )
        if normalize and width < 2:
            raise ValueError("Per-token normalization requires at least two features.")

    @staticmethod
    def validate_prediction_width(width: int | None) -> None:
        if type(width) is not int or width <= 0:
            raise ValueError(
                "A learned supervision head requires a positive input_dim."
            )

    @staticmethod
    def validate_classes(count: int | None) -> None:
        if type(count) is not int or count < 2:
            raise ValueError("Auxiliary task discovery requires at least two classes.")

    @staticmethod
    def validate_logits(logits: Tensor | None, target: Tensor | None) -> None:
        if (
            logits is None
            or target is None
            or logits.shape != target.shape
            or logits.ndim != 2
        ):
            raise ValueError("Expected matching student and teacher class logits.")

    @staticmethod
    def validate_labels(logits: Tensor | None, labels: Tensor | None) -> None:
        if (
            logits is None
            or labels is None
            or labels.shape != logits.shape[:-1]
            or labels.ndim != 1
            or labels.dtype != torch.long
        ):
            raise ValueError(
                "Expected integer labels and class scores for the same examples."
            )

    @staticmethod
    def validate_errors(batch: Comparison) -> None:
        if (
            batch.errors is None
            or batch.errors.shape != batch.weights.shape
            or batch.student.shape[:2] != batch.weights.shape
        ):
            raise ValueError(
                "Difficulty prediction requires aligned per-position errors."
            )


class DirectionalValidator(ComparisonValidator):
    @staticmethod
    def validate_decision(decisions: Tensor, path: str) -> None:
        if not (decisions == decisions[0]).all():
            raise ValueError(
                f"Directional supervision at {path} requires the same route and shape before and after perturbation."
            )

    @staticmethod
    def validate_direction(inputs: Tensor, mask: Tensor | None) -> None:
        if inputs.dtype not in (torch.float32, torch.float64):
            raise ValueError(
                "Directional supervision needs floating point inputs with at least 32 bits."
            )
        if (
            mask is None
            or mask.dtype != torch.bool
            or mask.ndim != inputs.ndim
            or any(
                m not in (1, n) for m, n in zip(mask.shape, inputs.shape, strict=True)
            )
        ):
            raise ValueError(
                "Directional supervision needs a boolean input_mask for visible coordinates."
            )

    @staticmethod
    def validate_correspondence(event: Event, other: Event | None, path: str) -> None:
        if (
            other is None
            or event.hidden.shape != other.hidden.shape
            or not torch.equal(event.rows, other.rows)
        ):
            raise ValueError(
                f"Directional supervision at {path} requires the same route and shape before and after perturbation."
            )
        if event.hidden.dtype not in (torch.float32, torch.float64):
            raise ValueError(
                "Directional responses require full-precision activations."
            )
