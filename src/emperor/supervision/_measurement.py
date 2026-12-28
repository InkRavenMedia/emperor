"""Join matching observations, resolve optional readouts and reduce a single objective."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.supervision._alignment import AlignedEvent
from emperor.supervision._base import Comparison, Scores
from emperor.supervision._context import Event
from emperor.supervision._cooperation import Cooperation
from emperor.supervision._options import (
    FrequencyOptions,
    SupervisionOptions,
    TargetOptions,
)
from emperor.supervision._schedule import EventReduction, EventSchedule
from emperor.supervision._validation.batch import BatchValidator
from emperor.supervision._variants.neuron_cooperation import (
    NeuronCooperationSupervision,
)

if TYPE_CHECKING:
    from emperor.supervision._base import Supervision
    from emperor.supervision._binding import Binding
    from emperor.supervision._context import SupervisionBatch, SupervisionContext
    from emperor.supervision._readout import Readouts


class Measurement:
    VALIDATOR = BatchValidator

    def __init__(
        self,
        binding: Binding,
        objective: Supervision,
        batch: SupervisionBatch,
        readouts: Readouts,
        seed: int,
    ) -> None:
        self.binding = binding
        self.objective = objective
        self.batch = batch
        self.readouts = readouts
        self.schedule = EventSchedule(binding, seed)
        self.reduction = EventReduction(batch.support, self.schedule)
        self.pending: list[AlignedEvent] = []

    def evaluate(
        self, student: SupervisionContext, reference: SupervisionContext
    ) -> Tensor:
        if isinstance(self.objective, NeuronCooperationSupervision):
            return Cooperation.evaluate(
                self.objective,
                student,
                reference,
                self.batch,
                self.schedule,
                self.reduction,
            )
        for group in self.pending:
            self.__measure(group)
        return self.reduction.loss()

    def prepare(
        self, student: SupervisionContext, reference: SupervisionContext
    ) -> None:
        if isinstance(self.objective, NeuronCooperationSupervision):
            return
        for stream, events in student.events.items():
            if stream.path not in self.binding.streams:
                continue
            path = self.binding.target_path or stream.path
            targets = reference.events.get(replace(stream, path=path), {})
            if self.binding.target_path is not None:
                # PyTorch's registration order need not match computation order.
                for trace in (
                    (student, reference) if student is not reference else (student,)
                ):
                    outputs = trace.events.get(replace(stream, path=path), {})
                    for step, source in trace.events.get(stream, {}).items():
                        if step in outputs:
                            self.VALIDATOR.validate_order(
                                self.binding.identity, source.order, outputs[step].order
                            )
            self.__stream(events, targets, stream.branch)
        if self.binding.readout and self.binding.cfg.frequency is FrequencyOptions.LAST:
            self.__last_readout()
        if self.binding.cfg.option in (
            SupervisionOptions.CLASSIFICATION_CONSISTENCY,
            SupervisionOptions.AUXILIARY_TASK_DISCOVERY,
        ):
            self.readouts.tracked.update(
                id(group.source.hidden) for group in self.pending
            )
            if self.binding.joint:
                self.readouts.tracked.update(
                    id(target.event.hidden)
                    for group in self.pending
                    for target in group.destinations
                )

    def __last_readout(self) -> None:
        # Keep simultaneous arrivals. A row that halted early still owns a last step.
        latest: dict[int, Tensor] = {}
        for group in self.pending:
            if group.branch not in latest:
                latest[group.branch] = self.batch.support.new_zeros(
                    self.batch.support.size(0), dtype=torch.long
                )
            ranks = latest[group.branch]
            rows = group.rows
            ranks[rows] = ranks[rows].clamp_min(group.index)
        for group in self.pending:
            group.restrict(latest[group.branch][group.rows] == group.index)
        self.pending = [group for group in self.pending if group.selected.numel()]

    def __stream(
        self, events: dict[int, Event], targets: dict[int, Event], branch: int
    ) -> None:
        pairs = {
            index: self.schedule.targets(index, targets)
            for index, event in events.items()
            if event.tracked
        }
        eligible = [index for index, available in pairs.items() if available]
        eligible = self.schedule.select(eligible)
        for index in eligible:
            for selection in pairs[index]:
                teachers = [targets[i] for i in selection.indices]
                group = AlignedEvent.match(
                    self.binding,
                    self.batch,
                    branch,
                    index,
                    events[index],
                    teachers,
                    selection.weights,
                )
                if group is not None:
                    self.pending.append(group)

    def __measure(self, group: AlignedEvent) -> None:
        left = group.source.hidden[group.selected]
        labels = self.batch.labels
        errors = self.readouts.errors
        example = Comparison(
            student=left,
            weights=group.support,
            valid=group.valid,
            labels=labels[group.rows] if labels is not None else None,
            errors=errors[group.rows] if errors is not None else None,
        )
        if self.binding.readout:
            example = self.__with_logits(example, group)
        elif self.binding.cfg.option is not SupervisionOptions.DIFFICULTY_PREDICTION:
            example = replace(
                example,
                target=self.objective.target_features(group, joint=self.binding.joint),
            )
        scores: Scores = self.objective(example)
        if self.reduction.diagnostics is not None:
            if example.logits is None:
                self.reduction.diagnostics.observe(
                    left, group.valid & (group.support > 0), left
                )
            else:
                watch = (
                    left
                    if self.binding.cfg.option
                    is SupervisionOptions.IMPROVEMENT_PREDICTION
                    else example.logits
                )
                self.reduction.diagnostics.observe(left[:, 0], scores.eligible, watch)
        self.reduction.add(
            group.index,
            group.rows,
            scores,
            group.source.branch_weight,
            branch=group.branch,
        )

    def __with_logits(self, example: Comparison, group: AlignedEvent) -> Comparison:
        improvement = (
            self.binding.cfg.option is SupervisionOptions.IMPROVEMENT_PREDICTION
        )
        if (
            self.binding.cfg.option is SupervisionOptions.CLASSIFICATION_CONSISTENCY
            and self.binding.target is TargetOptions.CURRENT
            and group.destinations
        ):
            self.readouts.current(
                group.source, group.destinations[0].event, self.binding
            )
        logits = (
            self.readouts.reference(group.source, self.binding)
            if improvement
            else self.readouts.student(group.source)
        )[group.selected]
        predictions: list[tuple[Tensor, Tensor]] = []
        if (
            self.binding.target is not TargetOptions.LABELS
            and self.binding.cfg.option
            is not SupervisionOptions.AUXILIARY_TASK_DISCOVERY
        ):
            for target in group.destinations:
                weight = target.weight[:, 0]
                if not weight.any():
                    continue
                value = self.readouts.reference(target.event, self.binding)[
                    target.positions
                ]
                predictions.append((value.masked_fill(weight[:, None] == 0, 0), weight))
        return replace(
            example,
            logits=logits,
            target_logits=predictions[0][0] if predictions else None,
            future_logits=tuple(predictions) if len(predictions) > 1 else (),
        )
