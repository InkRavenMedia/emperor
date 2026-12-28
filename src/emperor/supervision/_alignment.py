"""Join observations by sample identity and per-position availability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.supervision._options import TargetOptions
from emperor.supervision._validation.batch import BatchValidator

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._config import TemporalSupervisionConfig
    from emperor.supervision._context import Event, SupervisionBatch


@dataclass(frozen=True)
class Destination:
    event: Event
    positions: Tensor
    weight: Tensor


@dataclass
class AlignedEvent:
    VALIDATOR = BatchValidator

    branch: int
    index: int
    source: Event
    selected: Tensor
    valid: Tensor
    support: Tensor
    destinations: list[Destination]

    @property
    def rows(self) -> Tensor:
        return self.source.rows[self.selected]

    @staticmethod
    def __positions(rows: Tensor, other: Tensor) -> tuple[Tensor, Tensor]:
        """Rows may arrive in different orders or reach only one side of a route."""
        if rows is other:
            return torch.arange(rows.numel(), device=rows.device), torch.ones_like(
                rows, dtype=torch.bool
            )
        ordered, order = other.sort()
        indices = torch.searchsorted(ordered, rows.contiguous()).clamp_max(
            other.numel() - 1
        )
        return order[indices], ordered[indices] == rows

    @classmethod
    def match(
        cls,
        binding: Binding,
        batch: SupervisionBatch,
        branch: int,
        index: int,
        source: Event,
        events: list[Event],
        coefficients: tuple[float, ...],
    ) -> AlignedEvent | None:
        valid = source.valid if source.valid is not None else batch.valid[source.rows]
        support = (
            source.weights if source.weights is not None else batch.support[source.rows]
        )
        cls.VALIDATOR.validate_tokens(source.hidden, valid)
        if source.active is not None:
            valid = valid & source.active
        # The class token is protected from masking and still participates in
        # classification. Its own halting decision determines availability.
        active = valid
        if binding.readout:
            active = (
                torch.ones_like(valid[:, :1])
                if source.active is None
                else source.active[:, :1]
            )
        available: list[Tensor] = []
        locations: list[tuple[Event, Tensor, float]] = []
        for event, coefficient in zip(events, coefficients, strict=True):
            if not event.rows.numel():
                continue
            positions, matched = cls.__positions(source.rows, event.rows)
            eligible = active & matched[:, None]
            if event.valid is not None and not binding.readout:
                eligible = eligible & event.valid[positions]
            if event.active is not None:
                running = event.active[positions]
                eligible = eligible & (running[:, :1] if binding.readout else running)
            locations.append((event, positions, coefficient))
            available.append(eligible)
        if not available:
            return None
        # Latest K means the last K *available* future observations at this
        # position. Lost routes and earlier halting never supply dummy targets.
        limit = None
        if binding.target is TargetOptions.FINAL:
            limit = 1
        elif binding.target is TargetOptions.LAST_K_AVERAGE:
            limit = cast("TemporalSupervisionConfig", binding.cfg).last_k
        if limit is not None and len(available) > limit:
            seen = torch.zeros_like(active, dtype=torch.long)
            for i in reversed(range(len(available))):
                available[i] = available[i] & (seen < limit)
                seen = seen + available[i]
        mass = torch.zeros_like(active, dtype=torch.float32)
        for (_, _, coefficient), present in zip(locations, available, strict=True):
            mass = mass + present * coefficient
        selected = (mass > 0).any(1).nonzero().flatten()
        if not selected.numel():
            return None
        if not binding.readout:
            valid = valid & (mass > 0)
        denominator = mass[selected]
        denominator = denominator.masked_fill(denominator == 0, 1)
        destinations: list[Destination] = []
        for (event, positions, coefficient), present in zip(
            locations, available, strict=True
        ):
            weights = present[selected] * coefficient / denominator
            destinations.append(Destination(event, positions[selected], weights))
        return cls(
            branch,
            index,
            source,
            selected,
            valid[selected],
            support[selected],
            destinations,
        )

    def restrict(self, keep: Tensor) -> None:
        self.valid = self.valid[keep]
        self.support = self.support[keep]
        self.selected = self.selected[keep]
        self.destinations = [
            Destination(d.event, d.positions[keep], d.weight[keep])
            for d in self.destinations
        ]
