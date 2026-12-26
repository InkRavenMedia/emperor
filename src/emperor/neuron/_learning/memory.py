from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from emperor.neuron._neuron.core import Neuron


@dataclass(frozen=True)
class PreviousInputs:
    rows: Tensor
    hidden: Tensor
    valid: Tensor

    def match(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # A stable sort and the left insertion point select the first prior
        # occurrence of each row, even when several branches reached this site.
        previous, order = self.rows.sort(stable=True)
        positions = torch.searchsorted(previous, rows.contiguous()).clamp_max_(
            previous.numel() - 1
        )
        found = previous.index_select(0, positions) == rows
        indices = order.index_select(0, positions)

        # Drop all prior occurrences of a revisited row. Retain the rest in
        # their original order, sharing one index across all stored tensors.
        current = rows.sort().values
        positions = torch.searchsorted(current, self.rows).clamp_max_(rows.numel() - 1)
        retained = current.index_select(0, positions) != self.rows
        return found, indices, retained.nonzero().flatten()


class VisitMemory:
    def __init__(self, device: torch.device) -> None:
        self._previous: dict[Neuron, PreviousInputs] = {}
        self.element_count = torch.zeros((), dtype=torch.long, device=device)

    def clear(self) -> None:
        self._previous.clear()

    def recall_and_store(
        self, neuron: Neuron, rows: Tensor, incoming: Tensor, valid: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        previous = self._previous.get(neuron)
        current = incoming.detach()
        if not rows.numel():
            return (None, None) if previous is None else (current, valid)
        if previous is None:
            self._previous[neuron] = PreviousInputs(
                rows.clone(),
                current.clone(memory_format=torch.contiguous_format),
                valid.clone(),
            )
            return None, None

        found, indices, retained = previous.match(rows)
        overlap = valid & found[:, None] & previous.valid.index_select(0, indices)
        self.element_count += overlap.sum() * current.size(-1)
        combined = current + previous.hidden.index_select(0, indices)
        self._previous[neuron] = PreviousInputs(
            torch.cat((rows, previous.rows.index_select(0, retained))),
            torch.cat((current, previous.hidden.index_select(0, retained))),
            torch.cat((valid, previous.valid.index_select(0, retained))),
        )
        return combined.masked_fill_(~overlap[..., None], 0), overlap
