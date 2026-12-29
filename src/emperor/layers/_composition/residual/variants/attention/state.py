from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import torch
from torch import Tensor

from emperor.layers._composition.residual.base import ResidualState
from emperor.layers._composition.residual.validation import AttentionResidualValidator


@dataclass(slots=True)
class AttentionResidualState(ResidualState):
    VALIDATOR: ClassVar[type[AttentionResidualValidator]] = AttentionResidualValidator

    initial_source: Tensor
    block_size: int
    _completed_blocks: list[Tensor] = field(
        default_factory=list,
        init=False,
        repr=False,
    )
    _partial_block: Tensor | None = field(default=None, init=False, repr=False)
    _partial_count: int = field(default=0, init=False, repr=False)
    _next_source_padding: Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )

    _layout: Tensor | None = field(default=None, init=False, repr=False)
    _history_padding: list[Tensor] = field(
        default_factory=list[Tensor], init=False, repr=False
    )

    def align_layout(self, source: Tensor, target: Tensor) -> None:
        """Map completed sources by valid rank. A partial sum gains each new position on its next append."""
        if self._layout is not None:
            source = self._layout
        ordered = source.long().argsort(dim=1, stable=True)
        rank = (~target).long().cumsum(1) - 1
        absent = target | (rank >= (~source).sum(1, keepdim=True))
        index = ordered.gather(1, rank.clamp(0, source.size(1) - 1))
        previous = self._history_padding or [source] * (1 + len(self._completed_blocks))
        self._history_padding = [absent | mask.gather(1, index) for mask in previous]
        indices = index.unsqueeze(-1).expand(-1, -1, self.initial_source.size(-1))
        values = [
            value.gather(1, indices).masked_fill(absent.unsqueeze(-1), 0)
            for value in self.sources
        ]
        self.initial_source = values[0]
        self._completed_blocks = values[1 : 1 + len(self._completed_blocks)]
        if self._partial_block is not None:
            self._partial_block = values[-1]
        self._layout = target

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_positive_integer(
            self.block_size,
            name="block_size",
        )

    @property
    def sources(self) -> tuple[Tensor, ...]:
        partial_sources = ()
        if self._partial_block is not None:
            partial_sources = (self._partial_block,)
        return (self.initial_source, *self._completed_blocks, *partial_sources)

    @property
    def next_source_padding(self) -> Tensor | None:
        if self._layout is not None and self._next_source_padding is None:
            return torch.stack([*self._history_padding, self._layout])
        return getattr(self, "_next_source_padding", None)

    @next_source_padding.setter
    def next_source_padding(self, padding: Tensor | None) -> None:
        if padding is not None:
            depth = len(self._completed_blocks) + 2
            self.VALIDATOR.validate_source_padding(padding, self.initial_source, depth)
        self._next_source_padding = padding

    def append(self, raw_output: Tensor) -> None:
        if self._layout is not None:
            raw_output = raw_output.masked_fill(self._layout.unsqueeze(-1), 0)
        updated_partial_block = raw_output
        if self._partial_block is not None:
            updated_partial_block = self._partial_block + raw_output
        self._partial_block = updated_partial_block
        self._partial_count += 1
        if self._partial_count == self.block_size:
            self._completed_blocks.append(self._partial_block)
            if self._layout is not None:
                self._history_padding.append(self._layout)
            self._partial_block = None
            self._partial_count = 0
        self._next_source_padding = None

    def fork(self) -> AttentionResidualState:
        forked = AttentionResidualState(
            self.initial_source,
            block_size=self.block_size,
        )
        forked._completed_blocks = list(self._completed_blocks)
        forked._partial_block = self._partial_block
        forked._partial_count = self._partial_count
        forked._next_source_padding = self._next_source_padding
        forked._layout = self._layout
        forked._history_padding = list(self._history_padding)
        return forked

    def masked_fork(self, mask: Tensor) -> AttentionResidualState:
        """Do not reveal an erased input through a source saved by an earlier layer."""
        branch = self.fork()
        branch.initial_source = self.initial_source.masked_fill(mask, 0)
        branch._completed_blocks = [
            value.masked_fill(mask, 0) for value in self._completed_blocks
        ]
        if self._partial_block is not None:
            branch._partial_block = self._partial_block.masked_fill(mask, 0)
        return branch
