"""Committed events, eligible future targets and per-example normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.supervision._options import (
    FrequencyOptions,
    ReductionOptions,
    TargetOptions,
)
from emperor.supervision._validation.schedule import EventValidator

if TYPE_CHECKING:
    from emperor.supervision._base import Scores
    from emperor.supervision._binding import Binding
    from emperor.supervision._config import TemporalSupervisionConfig
    from emperor.supervision._context import Event
    from emperor.supervision._diagnostics import TermDiagnostics


@dataclass(frozen=True)
class Target:
    indices: tuple[int, ...]
    weights: tuple[float, ...] = (1.0,)


class EventSchedule:
    VALIDATOR = EventValidator

    def __init__(self, binding: Binding, seed: int = 0) -> None:
        self.binding = binding
        self.cfg = binding.cfg
        # A common scale cancels from the weighted mean. Normalize in
        # Python before converting coefficients to the tensor's dtype.
        weights = self.cfg.event_weights or ()
        scale = max(weights, default=1.0)
        self.weights = tuple(value / scale for value in weights)
        self.generator = (
            torch.Generator().manual_seed(seed)
            if self.cfg.frequency is FrequencyOptions.RANDOM
            else None
        )

    def select(self, eligible: list[int]) -> list[int]:
        selected = self.__sample(eligible)
        if not self.weights or not selected:
            return selected
        self.VALIDATOR.validate_weight_count(
            len(self.weights), max(selected), self.binding.identity
        )
        # Exclude zero weights before deciding the last available readout.
        return [i for i in selected if self.weights[i - 1] > 0]

    def __sample(self, eligible: list[int]) -> list[int]:
        option = self.cfg.frequency
        if option is FrequencyOptions.SELECTED:
            return [i for i in eligible if i in (self.cfg.steps or ())]
        if option is FrequencyOptions.INTERVAL:
            return [i for i in eligible if i % (self.cfg.interval or 1) == 0]
        if option is FrequencyOptions.RANDOM:
            probability = self.cfg.random_probability
            assert probability is not None
            return [
                i
                for i in eligible
                if bool(torch.rand((), generator=self.generator) < probability)
            ]
        return eligible

    def targets(self, source: int, events: dict[int, Event]) -> list[Target]:
        if not self.binding.temporal or self.binding.target_path is not None:
            return [Target((source,))] if source in events else []
        future = [i for i in events if i > source]
        if not future:
            return []
        temporal = cast("TemporalSupervisionConfig", self.cfg)
        choice = self.binding.target
        if choice in (TargetOptions.FINAL, TargetOptions.LAST_K_AVERAGE):
            limit = 1 if choice is TargetOptions.FINAL else (temporal.last_k or 1)
            base = events[future[0]].rows
            variable = any(
                events[i].active is not None or events[i].rows is not base
                for i in future
            )
            selected = tuple(future if variable else future[-limit:])
            return [Target(selected, (1 / len(selected),) * len(selected))]
        offsets = temporal.prediction_horizons or (1,)
        if choice is TargetOptions.WEIGHTED_FUTURE:
            pairs = [
                (source + offset, weight)
                for offset, weight in zip(
                    offsets, temporal.future_weights or (), strict=True
                )
                if source + offset in events and weight > 0
            ]
            if not pairs:
                return []
            indices, weights = zip(*pairs, strict=True)
            scale = max(weights)
            # AlignedEvent normalizes over the subset available at each position.
            return [Target(tuple(indices), tuple(w / scale for w in weights))]
        return [
            Target((source + offset,))
            for offset in offsets
            if source + offset in events
        ]


@dataclass
class BranchTotals:
    weight: float
    total: Tensor
    count: Tensor
    latest: Tensor


class EventReduction:
    """Reduce only eligible occurrences per row, then blend smooth-depth branches."""

    def __init__(self, reference: Tensor, schedule: EventSchedule) -> None:
        self.binding = schedule.binding
        self.weights = schedule.weights
        self.empty = reference.new_zeros(reference.shape[0], dtype=torch.float32)
        self.branches: dict[int, BranchTotals] = {}
        self.events = 0
        self.diagnostics: TermDiagnostics | None = None

    @property
    def count(self) -> Tensor:
        count = self.empty
        for group in self.branches.values():
            count = count + group.count * group.weight
        return count

    def add(
        self,
        index: int,
        rows: Tensor,
        scores: Scores,
        branch_weight: float = 1.0,
        *,
        branch: int = 0,
    ) -> None:
        self.events += 1
        cfg = self.binding.cfg
        coefficient = self.weights[index - 1] if self.weights else 1.0
        if branch not in self.branches:
            self.branches[branch] = BranchTotals(
                branch_weight, self.empty, self.empty, self.empty.long()
            )
        group = self.branches[branch]
        effective = scores.eligible.float() * coefficient
        values = scores.values.float().masked_fill(~scores.eligible, 0) * effective
        # A visit with too few pairs, a tied target or an escaped row is
        # ineligible even if the underlying activation exists.
        if (
            cfg.reduction is ReductionOptions.LAST
            or cfg.frequency is FrequencyOptions.LAST
        ):
            newest = group.latest[rows]
            reset = rows[(effective > 0) & (newest < index)]
            group.total = group.total.index_fill(0, reset, 0)
            group.count = group.count.index_fill(0, reset, 0)
            group.latest = group.latest.index_fill(0, reset, index)
            effective = effective.masked_fill(newest > index, 0)
            values = values.masked_fill(newest > index, 0)
        group.total = group.total.index_add(0, rows, values)
        group.count = group.count.index_add(0, rows, effective)

    def loss(self) -> Tensor:
        values = self.empty
        for group in self.branches.values():
            reduced = group.total
            if self.binding.cfg.reduction is not ReductionOptions.SUM:
                reduced = reduced / group.count.masked_fill(group.count == 0, 1)
            values = values + group.weight * reduced
        assert self.binding.cfg.weight is not None
        return values.sum() * (self.binding.cfg.weight / max(1, values.numel()))
