from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn.functional import pad

from emperor.layers._composition.recurrent.variants.standard import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState


@dataclass(frozen=True, kw_only=True)
class SegmentScanState(StandardRecurrentState):
    """Visibility is fixed across all scans and their depth handoffs."""

    padding: Tensor | None
    causal: bool


@dataclass(frozen=True, kw_only=True)
class SegmentMemoryState:
    """Batch-first view of one segment and its incoming memory."""

    memory: Tensor
    content: Tensor
    padding: Tensor | None
    causal: bool
    batch_axis: int

    def augmented_input(self, mix: bool) -> tuple[Tensor, Tensor | None]:
        width = self.memory.size(1)
        # Both ends use the same previous writes, including for a short tail.
        hidden = torch.cat((self.memory, self.content, self.memory), dim=1)
        padding = None
        if self.padding is not None:
            padding = pad(self.padding, (width, width), value=False)
            hidden = hidden.masked_fill(padding.unsqueeze(-1), 0)
        if mix:
            hidden = self.__mix_rows(hidden, padding)
        return hidden, padding

    def transition_input(
        self, source: LayerState, hidden: Tensor, padding: Tensor | None
    ) -> LayerState:
        masks: dict[str, Tensor | None] = {}
        for key in ("key_padding_mask", "target_key_padding_mask"):
            if hasattr(source, key):
                masks[key] = padding
        for key in ("input_mask", "skip_mask"):
            if padding is not None and getattr(source, key, None) is not None:
                masks[key] = (~padding).movedim(0, self.batch_axis).unsqueeze(-1)
        for key in ("attention_mask", "target_attention_mask"):
            if hasattr(source, key):
                length = hidden.size(1)
                masks[key] = (
                    torch.ones(
                        length, length, dtype=torch.bool, device=hidden.device
                    ).triu(1)
                    if self.causal
                    else None
                )
        return replace(
            source,
            hidden=hidden.movedim(0, self.batch_axis),
            loss=None,
            halting_state=None,
            **masks,
        )

    def __mix_rows(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        """A pointwise model needs an explicit path from data to write positions."""
        values = hidden.to(torch.promote_types(hidden.dtype, torch.float32))
        if self.causal:
            total = values.cumsum(1)
            if padding is None:
                counts = torch.arange(1, hidden.size(1) + 1, device=hidden.device)[
                    None, :
                ]
            else:
                counts = (~padding).cumsum(1)
            pooled = total / counts.unsqueeze(-1)
        elif padding is None:
            pooled = values.mean(dim=1, keepdim=True)
        else:
            counts = (~padding).sum(dim=1, keepdim=True)
            pooled = values.sum(dim=1, keepdim=True) / counts.unsqueeze(-1)
        mixed = hidden + pooled.to(hidden.dtype)
        return mixed if padding is None else mixed.masked_fill(padding.unsqueeze(-1), 0)

    def split_output(self, output: Tensor) -> tuple[Tensor, Tensor]:
        hidden = output.movedim(self.batch_axis, 0)
        width = self.memory.size(1)
        content = hidden[:, width:-width]
        writes = hidden[:, -width:]
        if self.padding is not None:
            content = content.masked_fill(self.padding.unsqueeze(-1), 0)
            writes = torch.where(
                self.padding.all(1)[:, None, None], self.memory, writes
            )
        return content, writes
