"""One independently configurable criterion, producing one value per example."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.nn import Module
from emperor.supervision._validation.shape import ComparisonValidator

if TYPE_CHECKING:
    from emperor.supervision._alignment import AlignedEvent
    from emperor.supervision._binding import Binding
    from emperor.supervision._config import SupervisionConfig
    from emperor.supervision._context import SupervisionContext
    from emperor.supervision._losses import LossConfig
    from emperor.supervision._views import Views


@dataclass(frozen=True, kw_only=True)
class Comparison:
    """A single aligned event. Rows and positions have already been matched."""

    student: Tensor
    weights: Tensor
    valid: Tensor
    target: Tensor | None = None
    logits: Tensor | None = None
    target_logits: Tensor | None = None
    labels: Tensor | None = None
    errors: Tensor | None = None
    future_logits: tuple[tuple[Tensor, Tensor], ...] = ()


@dataclass(frozen=True)
class Scores:
    values: Tensor
    eligible: Tensor

    @classmethod
    def weighted(cls, values: Tensor, weights: Tensor) -> Scores:
        """Reduce positions while retaining empty-row information for event reduction."""
        weights = weights.flatten(1).float()
        values = values.reshape_as(weights).float()
        total = weights.sum(dim=1)
        summed = (values.masked_fill(weights == 0, 0) * weights).sum(dim=1)
        return cls(summed / total.masked_fill(total == 0, 1), total > 0)

    @classmethod
    def selected(cls, values: Tensor, eligible: Tensor) -> Scores:
        return cls(
            values.new_zeros(eligible.shape).masked_scatter(eligible, values), eligible
        )

    @classmethod
    def empty(cls, student: Tensor) -> Scores:
        zeros = student.float().flatten(1)[:, :0].sum(dim=1)
        return cls(zeros, torch.zeros_like(zeros, dtype=torch.bool))


class Supervision(Module, ABC):
    """The configuration owns construction. The enclosing pass owns event weights."""

    VALIDATOR = ComparisonValidator
    clean_reference = False

    def __init__(self, cfg: SupervisionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.criterion = cast("LossConfig", cfg.loss)

    def pair(
        self, views: Views, binding: Binding
    ) -> tuple[SupervisionContext, SupervisionContext]:
        if binding.local:
            return views.live.local.request(binding), views.live.context
        student, mask = views.masked(binding)
        reference = views.reference(binding, mask) if self.clean_reference else student
        return student, reference

    def target_features(self, group: AlignedEvent, *, joint: bool) -> Tensor:
        """A current event has exactly one aligned destination."""
        (destination,) = group.destinations
        event = destination.event
        target = (
            event.router_inputs if event.router_inputs is not None else event.hidden
        )
        return (target if joint else target.detach())[destination.positions]

    @abstractmethod
    def forward(self, comparison: Comparison) -> Scores:
        """Compare a single aligned group of examples."""
