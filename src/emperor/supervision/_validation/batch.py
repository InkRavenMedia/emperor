from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.supervision._context import SupervisionBatch


class BatchValidator:
    @staticmethod
    def validate_input(
        student: Tensor,
        batch: SupervisionBatch,
        *,
        batch_first: bool,
        needs_classifier: bool,
        classifier: object | None,
    ) -> None:
        axis = 0 if batch_first else 1
        if student.ndim <= axis or student.size(axis) != batch.support.size(0):
            raise ValueError(
                "Supervision and student input must have the same batch size."
            )
        if student.device != batch.support.device:
            raise ValueError("Supervision and student input must share a device.")
        if needs_classifier and classifier is None:
            raise ValueError("Supply the live classifier for class-based supervision.")

    @staticmethod
    def validate_order(name: str, source: int, target: int) -> None:
        if target <= source:
            raise ValueError(
                f"{name} requires a target_path that completes later than its source in the forward pass."
            )

    @staticmethod
    def validate_checkpoint(
        state: dict[str, object], identity: tuple[str, ...]
    ) -> None:
        step = state.get("mask_step")
        seed = state.get("mask_seed")
        if (
            state.get("identity") != identity
            or type(step) is not int
            or step < 0
            or type(seed) is not int
            or seed < 0
        ):
            raise ValueError(
                "The checkpoint's supervision settings or mask counter do not match this model."
            )

    @classmethod
    def validate(cls, batch: SupervisionBatch) -> None:
        if (
            batch.support.ndim != 2
            or batch.support.shape != batch.valid.shape
            or batch.valid.dtype != torch.bool
        ):
            raise ValueError(
                "Supervision requires aligned [batch, positions] support and boolean validity."
            )
        if (
            batch.valid.device != batch.support.device
            or not torch.isfinite(batch.support).all()
            or (batch.support < 0).any()
        ):
            raise ValueError(
                "Supervision support must be finite and nonnegative on the validity device."
            )
        if batch.labels is not None and (
            batch.labels.shape != batch.support.shape[:1]
            or batch.labels.device != batch.support.device
            or batch.labels.dtype != torch.long
        ):
            raise ValueError(
                "Expected one integer supervision label on the same device per example."
            )
        if not 0 <= batch.mask_ratio <= 1:
            raise ValueError("Supervision mask ratio must be in [0, 1].")

    @staticmethod
    def validate_mask_shape(mask: Tensor | None, hidden: Tensor) -> None:
        if mask is None or mask.dtype != torch.bool or mask.ndim != hidden.ndim:
            raise ValueError("Supply the boolean input_mask for this supervision view.")
        if mask.device != hidden.device:
            raise ValueError("The mask and input must share a device.")
        if any(
            m != h and m != 1 for m, h in zip(mask.shape, hidden.shape, strict=True)
        ):
            raise ValueError("The mask must broadcast to the input shape.")

    @staticmethod
    def validate_tokens(hidden: Tensor, valid: Tensor) -> None:
        if (
            hidden.ndim != 3
            or hidden.shape[:2] != valid.shape
            or valid.dtype is not torch.bool
        ):
            raise ValueError(
                "Expected batch-first representations and matching valid token positions."
            )

    @staticmethod
    def validate_clean(clean: Tensor | None, student: Tensor) -> None:
        if clean is None or clean.shape != student.shape:
            raise ValueError("Clean targets require a matching unmasked input.")
        if clean.dtype != student.dtype or clean.device != student.device:
            raise ValueError("Clean and student input must share a dtype and device.")
