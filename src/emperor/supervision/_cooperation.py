"""Settle delayed message credit after the paired clean cluster has finished."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from emperor.supervision._context import Stream
from emperor.supervision._validation.cooperation import CooperationEventValidator

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.supervision._context import SupervisionBatch, SupervisionContext
    from emperor.supervision._schedule import EventReduction, EventSchedule
    from emperor.supervision._variants.neuron_cooperation import (
        NeuronCooperationSupervision,
    )


class Cooperation:
    VALIDATOR = CooperationEventValidator

    @classmethod
    def evaluate(
        cls,
        objective: NeuronCooperationSupervision,
        student: SupervisionContext,
        reference: SupervisionContext,
        batch: SupervisionBatch,
        schedule: EventSchedule,
        reduction: EventReduction,
    ) -> Tensor:
        # Compare in the units of the outgoing messages, before task normalization.
        targets = reference.events.get(Stream("#cooperation", 0), {})
        cls.VALIDATOR.validate_observations(len(targets), len(student.mixtures))
        target = targets[1].hidden.detach()
        support = batch.support * batch.valid
        visits = [
            index
            for index, mixture in enumerate(student.mixtures, start=1)
            if mixture.gates.size(1) > 1
        ]
        for visit in schedule.select(visits):
            mixture = student.mixtures[visit - 1]
            if reduction.diagnostics is not None:
                mixture = replace(mixture, gates=mixture.gates.view_as(mixture.gates))
                reduction.diagnostics.observe(
                    mixture.hidden, support > 0, mixture.gates
                )
            scores = objective.contributions(mixture, target, support)
            reduction.add(visit, student.rows, scores)
        return reduction.loss()
