from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from emperor.compression._methods import TokenMergeConfig
from emperor.compression._projection import RowProjection
from emperor.compression._slots import SlotCompression
from emperor.compression._variants.spatial_validation import TokenMergeValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class TokenMergeCompression(SlotCompression):
    """Merge similar adjacent groups and track their original members."""

    METHOD_CONFIG = TokenMergeConfig
    VALIDATOR = TokenMergeValidator

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        settings = self.cfg.method_or_default(TokenMergeConfig)
        self.temperature = settings.temperature or 1.0
        self.similarity_model = (
            RowProjection(
                settings.similarity_model_config, self.feature_width, self.feature_width
            )
            if settings.similarity_model_config is not None
            else None
        )

    def _pool(
        self, tokens: Tensor, state_type: type[LayerState], batch_size: int
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if tokens.size(1) <= self.slot_budget:
            # The block can update slots in place. Keep caller inputs and
            # original-position decoder queries independent of those writes.
            return tokens.clone(), None, None
        descriptors, loss = (
            self.similarity_model(tokens, state_type, batch_size=batch_size)
            if self.similarity_model is not None
            else (None, None)
        )
        scale = self._temperature(self.temperature, tokens)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            dtype = torch.promote_types(tokens.dtype, torch.float32)
            totals = self.__weighted_totals(tokens.to(dtype), descriptors, scale)
            mappings: list[Tensor] = []
            while totals.size(1) > self.slot_budget:
                totals, mapping = self.__merge(totals)
                if mapping is not None:
                    mappings.append(mapping)
            pooled = totals[..., 1 : 1 + self.feature_width] / totals[..., :1]

        # Compose from the shortest map backwards so each index is read once.
        membership = mappings.pop() if mappings else None
        while mappings and membership is not None:
            membership = membership.gather(1, mappings.pop())
        return pooled.to(tokens.dtype), loss, membership

    def __weighted_totals(
        self, tokens: Tensor, descriptors: Tensor | None, scale: float
    ) -> Tensor:
        # Each row stores its mass, weighted values and (if different) weighted
        # matching features. Learned masses give a gradient despite hard matches.
        if descriptors is None:
            return torch.cat((torch.ones_like(tokens[..., :1]), tokens), dim=-1)
        keys = self._similarity_keys(descriptors, tokens.dtype)
        mass = F.softplus(keys.mean(dim=-1, keepdim=True) / scale)
        precision = torch.finfo(tokens.dtype)
        mass = mass.clamp(
            precision.eps, math.sqrt(precision.max / (4 * tokens.size(1)))
        )
        return torch.cat((mass, mass * tokens, (mass * keys).detach()), dim=-1)

    def __merge(self, totals: Tensor) -> tuple[Tensor, Tensor | None]:
        batch, length, _ = totals.shape
        merge_count = min(length // 2, length - self.slot_budget)
        keys = totals.detach()
        centers = keys[..., -self.feature_width :] / keys[..., :1]
        distances = (centers[:, 1:] - centers[:, :-1]).square().mean(dim=-1)
        left, right = distances[:, ::2], distances[:, 1::2]
        if length % 2 == 0:
            right = F.pad(right, (0, 1), value=torch.inf)

        # Odd sources can only merge into even destinations. Prefer the left
        # destination on ties and earlier sources when the budget cuts a round.
        selected = torch.ones_like(left, dtype=torch.bool)
        remaining = None
        if merge_count < length // 2:
            ranking = torch.minimum(left, right).argsort(dim=1, stable=True)
            remaining = ranking[:, merge_count:]
            selected.scatter_(1, remaining, False)
        to_right = selected & (right < left)

        # Add each neighbor separately, avoiding unordered floating-point
        # scatter sums when two sources choose the same destination.
        even, odd = totals[:, ::2], totals[:, 1::2]
        from_right = odd.masked_fill((~selected | to_right).unsqueeze(-1), 0)
        from_left = odd.masked_fill(~to_right.unsqueeze(-1), 0)
        groups = (
            even
            + F.pad(from_right, (0, 0, 0, length % 2))
            + F.pad(from_left, (0, 0, 1, 0))[:, : even.size(1)]
        )
        if remaining is not None:
            groups = self.__interleave(groups, odd, remaining)
        if not self.use_native_decoder:
            return groups, None

        removed = selected.new_zeros((batch, length))
        removed[:, 1::2] = selected
        membership = (~removed).cumsum(dim=1) - 1
        membership[:, 1::2] += to_right
        return groups, membership

    @staticmethod
    def __interleave(even: Tensor, odd: Tensor, remaining: Tensor) -> Tensor:
        batch, count, width = even.shape
        positions = torch.arange(count, device=even.device).expand(batch, -1) * 2
        order = torch.cat((positions, remaining * 2 + 1), dim=1).argsort(dim=1)
        kept = odd.gather(1, remaining.unsqueeze(-1).expand(-1, -1, width))
        groups = torch.cat((even, kept), dim=1)
        return groups.gather(1, order.unsqueeze(-1).expand(-1, -1, width))

    def _expand(
        self,
        slots: Tensor,
        context: object,
        state_type: type[LayerState],
        batch_size: int,
    ) -> tuple[Tensor, None]:
        if context is None:
            return slots, None
        membership = cast(Tensor, context)
        indices = membership.unsqueeze(-1).expand(-1, -1, self.feature_width)
        return slots.gather(1, indices), None
