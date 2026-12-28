"""Runtime contracts for selected class readouts and token comparisons."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from emperor.supervision._validation.shape import ComparisonValidator

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.supervision._base import Comparison
    from emperor.supervision._context import Mixture


class ReadoutValidator(ComparisonValidator):
    @classmethod
    def validate_readout(
        cls, batch: Comparison, *, labels_required: bool, reference_required: bool
    ) -> None:
        logits = batch.logits
        labels = batch.labels
        if labels_required or labels is not None:
            cls.validate_labels(logits, labels)
        if reference_required:
            cls.validate_logits(logits, batch.target_logits)
        assert logits is not None
        if (
            batch.student.ndim == 0
            or logits.shape[0] != batch.student.shape[0]
            or logits.device != batch.student.device
        ):
            raise ValueError(
                "The classifier must supply logits for the same student rows and device."
            )
        if labels is not None:
            if labels.device != logits.device or (labels >= logits.shape[-1]).any():
                raise ValueError(
                    "Expected labels on the logits device within the class range."
                )

    @staticmethod
    def validate_class_token(
        batch: Comparison, input_dim: int, num_classes: int | None = None
    ) -> None:
        if (
            batch.student.ndim != 3
            or batch.student.size(1) == 0
            or batch.student.size(2) != input_dim
        ):
            raise ValueError(f"Expected a leading class token of width {input_dim}.")
        if (
            num_classes is not None
            and batch.logits is not None
            and batch.logits.size(-1) != num_classes
        ):
            raise ValueError(
                f"The discovery generator requires logits for {num_classes} classes."
            )


class TokenObjectiveValidator(ComparisonValidator):
    @classmethod
    def validate_difficulty(cls, batch: Comparison, input_dim: int) -> None:
        cls.validate_errors(batch)
        cls.validate_support(batch)
        if batch.student.ndim != 3 or batch.student.size(-1) != input_dim:
            raise ValueError(
                f"Difficulty prediction requires token vectors of width {input_dim}."
            )
        assert batch.errors is not None
        if (
            not batch.errors.is_floating_point()
            or batch.errors.device != batch.student.device
        ):
            raise ValueError(
                "Difficulty prediction requires floating task errors on the student device."
            )

    @staticmethod
    def validate_selected_errors(errors: Tensor) -> None:
        if not errors.isfinite().all():
            raise ValueError(
                "Difficulty prediction requires finite task errors at eligible tokens."
            )

    @classmethod
    def validate_router(cls, batch: Comparison) -> None:
        cls.validate_support(batch)
        target = batch.target
        if (
            target is None
            or target.ndim != 3
            or batch.student.ndim != 3
            or batch.student.shape[:2] != target.shape[:2]
            or batch.weights.shape != target.shape[:2]
            or target.device != batch.student.device
        ):
            raise ValueError("Router scores and inputs must align by row and position.")
        if batch.student.size(-1) < 2 or not target.size(-1):
            raise ValueError(
                "Routing requires at least two destinations and a nonempty input vector."
            )
        if not batch.student.is_floating_point() or not target.is_floating_point():
            raise TypeError("Router scores and input vectors must be floating point.")


class CooperationValidator(TokenObjectiveValidator):
    @staticmethod
    def validate_gates(gates: Tensor) -> None:
        if (
            gates.ndim != 2
            or not gates.is_floating_point()
            or not (gates.isfinite() & (gates >= 0)).all()
        ):
            raise ValueError(
                "Neuron cooperation needs finite nonnegative gates per row and route."
            )

    @classmethod
    def validate_utilities(cls, batch: Comparison) -> None:
        cls.validate_gates(batch.student)
        cls.validate_support(batch)
        if (
            batch.target is None
            or batch.target.shape != batch.student.shape
            or batch.valid.shape != batch.student.shape
            or batch.target.device != batch.student.device
            or not batch.target.is_floating_point()
        ):
            raise ValueError(
                "Neuron cooperation needs one utility and availability flag per gate."
            )
        if not batch.target[batch.valid].isfinite().all():
            raise ValueError("Available message utilities must be finite.")

    @classmethod
    def validate_mixture(
        cls, mixture: Mixture, teacher: Tensor, support: Tensor
    ) -> None:
        hidden, gates = mixture.hidden, mixture.gates
        cls.validate_gates(gates)
        if (
            hidden.ndim != 3
            or hidden.shape != teacher.shape
            or hidden.shape[:2] != support.shape
            or hidden.size(0) != gates.size(0)
            or not hidden.size(-1)
            or not teacher.is_floating_point()
            or not hidden.is_floating_point()
            or any(value.device != gates.device for value in (hidden, support, teacher))
        ):
            raise ValueError(
                "Neuron mixture and teacher must align with support by row, position and feature."
            )
        if not (support.isfinite() & (support >= 0)).all():
            raise ValueError(
                "Neuron cooperation support must be finite and nonnegative."
            )
        for message in mixture.messages:
            rows, slots = message.rows, message.slots
            if (
                rows.ndim != 1
                or rows.shape != slots.shape
                or rows.dtype != torch.long
                or slots.dtype != torch.long
                or rows.device != gates.device
                or slots.device != gates.device
                or message.hidden.shape != (rows.numel(), *hidden.shape[1:])
                or message.hidden.device != hidden.device
                or not message.hidden.is_floating_point()
            ):
                raise ValueError(
                    "Message rows, slots and hidden vectors must align with the mixture."
                )
        if not mixture.messages:
            return
        rows = torch.cat([message.rows for message in mixture.messages])
        slots = torch.cat([message.slots for message in mixture.messages])
        if (
            (rows < 0)
            | (rows >= gates.size(0))
            | (slots < 0)
            | (slots >= gates.size(1))
        ).any():
            raise ValueError("Message row or slot is outside this mixture.")
        indices = (rows * gates.size(1) + slots).sort().values
        if (indices[1:] == indices[:-1]).any():
            raise ValueError("Duplicate message for the same row and slot.")
