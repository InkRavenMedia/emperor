from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor.compression._methods import LocalPoolConfig
from emperor.compression._options import LocalPoolOptions
from emperor.compression._slots import SlotCompression
from emperor.compression._variants.local_groups import LocalGroups
from emperor.compression._variants.local_validation import LocalPoolValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class LocalPoolCompression(SlotCompression):
    """Reduce contiguous groups, then repeat their values or interpolate centers."""

    METHOD_CONFIG = LocalPoolConfig
    VALIDATOR = LocalPoolValidator

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        settings = self.cfg.method_or_default(LocalPoolConfig)
        self.group_size = settings.group_size
        self.pooling = settings.pooling or LocalPoolOptions.MEAN
        self.interpolate = bool(settings.interpolation_flag)
        if self.pooling is LocalPoolOptions.LEARNED:
            self.logits = nn.Parameter(torch.zeros(settings.capacity(self.cfg)))

    def _pool(
        self, tokens: Tensor, state_type: type[LayerState], batch_size: int
    ) -> tuple[Tensor, None, LocalGroups | None]:
        if self.group_size is not None:
            self.VALIDATOR.validate_local_size(
                self.group_size, tokens.size(1), self.slot_budget
            )
        groups = LocalGroups.for_tokens(tokens, self.slot_budget, self.group_size)
        if self.pooling is LocalPoolOptions.LEARNED:
            slots = self.__weighted_mean(tokens, groups)
        else:
            reduction = "amax" if self.pooling is LocalPoolOptions.MAX else "mean"
            slots = groups.reduce(
                tokens, groups.membership, groups.sizes.numel(), reduction
            )
        return slots, None, groups if self.use_native_decoder else None

    def __weighted_mean(self, tokens: Tensor, groups: LocalGroups) -> Tensor:
        count = groups.sizes.numel()
        largest_group = self.group_size or (tokens.size(1) + count - 1) // count
        width = min(self.logits.numel(), largest_group, tokens.size(1))
        packed, _ = groups.pack(tokens, width)
        # The same within-group logits apply to every example, group and feature.
        # Mask before normalization so padding carries no probability mass.
        padding = torch.arange(width, device=tokens.device) >= groups.sizes[:, None]
        dtype = torch.promote_types(tokens.dtype, torch.float32)
        scores = self.logits[:width].to(dtype).expand(count, width)
        weights = scores.masked_fill(padding, -torch.inf).softmax(-1)
        return (packed.to(dtype) * weights[None, :, :, None]).sum(2).to(tokens.dtype)

    def _expand(
        self,
        slots: Tensor,
        context: object,
        state_type: type[LayerState],
        batch_size: int,
    ) -> tuple[Tensor, None]:
        groups = cast(LocalGroups, context)
        if self.interpolate and slots.size(1) > 1:
            return groups.interpolate(slots), None
        return slots.index_select(1, groups.membership), None
