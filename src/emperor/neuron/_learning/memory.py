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
        if previous is None:
            self._previous[neuron] = PreviousInputs(rows, current.clone(), valid)
            return None, None

        matches = rows[:, None] == previous.rows[None, :]
        found, indices = matches.long().max(dim=1)
        overlap = (
            valid & found.bool()[:, None] & previous.valid.index_select(0, indices)
        )
        self.element_count += overlap.sum() * current.size(-1)
        combined = current + previous.hidden.index_select(0, indices)
        retained = ~matches.any(dim=0)
        self._previous[neuron] = PreviousInputs(
            torch.cat((rows, previous.rows[retained])),
            torch.cat((current, previous.hidden[retained])),
            torch.cat((valid, previous.valid[retained])),
        )
        return combined.masked_fill(~overlap[..., None], 0), overlap
