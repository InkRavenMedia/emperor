from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.compression._methods import SpectralConfig
from emperor.compression._slots import SlotCompression

if TYPE_CHECKING:
    from emperor.layers import LayerState


class SpectralCompression(SlotCompression):
    METHOD_CONFIG = SpectralConfig

    def _pool(
        self, tokens: Tensor, state_type: type[LayerState], batch_size: int
    ) -> tuple[Tensor, None, Tensor | None]:
        length = tokens.size(1)
        count = min(self.slot_budget, length)
        dtype = torch.promote_types(tokens.dtype, torch.float32)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            frequencies = torch.arange(count, device=tokens.device)
            positions = torch.arange(length, device=tokens.device)
            phase = (frequencies[:, None] * (2 * positions + 1)) % (4 * length)
            basis = (phase.to(dtype) * (math.pi / (2 * length))).cos()
            basis.mul_(math.sqrt(2 / length))
            basis[0].fill_(1 / math.sqrt(length))
            slots = basis @ tokens.to(dtype)
        return slots.to(tokens.dtype), None, basis if self.use_native_decoder else None

    def _expand(
        self,
        slots: Tensor,
        context: object,
        state_type: type[LayerState],
        batch_size: int,
    ) -> tuple[Tensor, None]:
        basis = cast(Tensor, context)
        with torch.autocast(device_type=slots.device.type, enabled=False):
            restored = basis.T @ slots.to(basis.dtype)
        return restored.to(slots.dtype), None
