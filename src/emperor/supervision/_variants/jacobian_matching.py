from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.supervision._context import SupervisionContext
from emperor.supervision._predictor import RepresentationSupervision
from emperor.supervision._validation.shape import DirectionalValidator

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._config import JacobianMatchingSupervisionConfig
    from emperor.supervision._context import SupervisionBatch
    from emperor.supervision._views import Views


class JacobianMatchingSupervision(RepresentationSupervision):
    """Compare directional derivatives evaluated along a common visible perturbation."""

    VALIDATOR = DirectionalValidator

    def __init__(self, cfg: JacobianMatchingSupervisionConfig) -> None:
        super().__init__(cfg)
        assert cfg.epsilon is not None
        self.epsilon = cfg.epsilon

    def pair(
        self, views: Views, binding: Binding
    ) -> tuple[SupervisionContext, SupervisionContext]:
        # A small finite difference suffers catastrophic cancellation in BF16.
        # The primary task stays under its ordinary autocast policy.
        mixed = torch.is_autocast_enabled(views.student.device.type)
        batch_first = views.kwargs.get("batch_first") is not False
        delta = self.perturbation(
            views.student, views.batch, views.generator, batch_first=batch_first
        )
        clean = views.reference_input(binding)
        base = (
            views.require(binding, views.student, full_precision=True)
            if mixed
            else views.live.context
        )
        target = views.require(binding, clean, teacher=True, full_precision=mixed)
        left = views.require(binding, views.student + delta, full_precision=mixed)
        right = views.require(
            binding, clean + delta, teacher=True, full_precision=mixed
        )
        ordered = delta if batch_first else delta.transpose(0, 1)
        visible = ordered.flatten(1).ne(0).any(1)
        student = SupervisionContext(base.rows)
        reference = SupervisionContext(target.rows)
        views.differences.append(
            DirectionalResponse(self, student, base, left, binding.paths, visible)
        )
        views.differences.append(
            DirectionalResponse(self, reference, target, right, binding.paths, visible)
        )
        return student, reference

    def perturbation(
        self,
        inputs: Tensor,
        batch: SupervisionBatch,
        generator: torch.Generator,
        *,
        batch_first: bool = True,
    ) -> Tensor:
        mask = batch.input_mask
        self.VALIDATOR.validate_direction(inputs, mask)
        assert mask is not None
        visible = ~mask
        if inputs.ndim == 3:
            valid = batch.valid if batch_first else batch.valid.T
            visible = visible & valid.unsqueeze(-1)
        signs = (
            torch.empty_like(inputs)
            .bernoulli_(0.5, generator=generator)
            .mul_(2)
            .sub_(1)
        )
        return signs.masked_fill_(~visible, 0).mul_(self.epsilon)


@dataclass
class DirectionalResponse:
    objective: JacobianMatchingSupervision
    destination: SupervisionContext
    base: SupervisionContext
    shifted: SupervisionContext
    paths: tuple[str, ...]
    visible: Tensor

    def compute(self) -> None:
        for stream, events in self.base.events.items():
            if stream.path not in self.paths:
                continue
            comparisons = self.shifted.events.get(stream, {})
            self.destination.events[stream] = {}
            for index, event in events.items():
                other = comparisons.get(index)
                if other is None and self.shifted.halted_before(stream, index):
                    continue
                self.objective.VALIDATOR.validate_correspondence(
                    event, other, stream.path
                )
                assert other is not None
                slope = (other.hidden - event.hidden) / self.objective.epsilon
                # The perturbation can change the stopping time. A frozen
                # token has no corresponding update for this difference.
                active = self.visible[event.rows, None].expand(event.hidden.shape[:2])
                if event.active is not None:
                    active = active & event.active
                if other.active is not None:
                    active = active & other.active
                self.destination.events[stream][index] = replace(
                    event, hidden=slope, active=active
                )
