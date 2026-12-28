from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import pad

from emperor.layers._state import CausalPrefixLayerState


@dataclass(frozen=True)
class ThoughtPrefix:
    """One private prompt per example ending at the same public input column."""

    hidden: Tensor
    padding: Tensor
    last: Tensor
    batch_axis: int

    @classmethod
    def create(
        cls,
        prompt: Tensor,
        padding: Tensor,
        additions: tuple[Tensor, ...],
        index: int,
        batch_axis: int,
    ) -> ThoughtPrefix:
        inserted = torch.stack([value[:, index] for value in additions], dim=1)
        raw = torch.cat((prompt[:, : index + 1], inserted), dim=1)
        invalid = pad(padding[:, : index + 1], (0, len(additions)), value=False)
        # Stable compaction keeps valid tokens in order and the begin marker
        # adjacent to the last valid token. All padding goes after the endpoint.
        valid_counts = (~invalid).cumsum(1)
        length = valid_counts[:, -1:]
        order = torch.where(invalid, length + invalid.cumsum(1), valid_counts) - 1
        ordered = torch.zeros_like(raw).scatter(
            1, order.unsqueeze(-1).expand_as(raw), raw
        )
        mask = torch.arange(raw.size(1), device=raw.device) >= length
        return cls(
            ordered.masked_fill(mask.unsqueeze(-1), 0),
            mask,
            length[:, 0] - 1,
            batch_axis,
        )

    def inputs(self, mix: bool) -> CausalPrefixLayerState:
        hidden = self.hidden
        length = hidden.size(1)
        if mix:
            values = hidden.to(torch.promote_types(hidden.dtype, torch.float32))
            counts = torch.arange(1, length + 1, device=hidden.device).unsqueeze(-1)
            mixed = hidden + (values.cumsum(1) / counts).to(hidden.dtype)
            hidden = mixed.masked_fill(self.padding.unsqueeze(-1), 0)
        return CausalPrefixLayerState(
            hidden.movedim(0, self.batch_axis),
            target_attention_mask=torch.ones(
                length, length, device=hidden.device, dtype=torch.bool
            ).triu(1),
            target_key_padding_mask=self.padding,
        )

    def endpoint(self, hidden: Tensor) -> Tensor:
        values = hidden.movedim(self.batch_axis, 0)
        rows = torch.arange(values.size(0), device=values.device)
        return values[rows, self.last]
