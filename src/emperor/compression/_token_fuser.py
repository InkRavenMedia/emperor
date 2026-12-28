from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor.compression._decoder_validation import TokenFuserValidator
from emperor.compression._methods import DecoderConfig, TokenFuserDecoderConfig
from emperor.compression._projection import RowProjection
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.layers import LayerState


class TokenFuserDecoder(Module):
    """Predict independent sigmoid gates at original positions, with optional slot mixing."""

    VALIDATOR = TokenFuserValidator

    def __init__(
        self, config: TokenFuserDecoderConfig, overrides: DecoderConfig | None = None
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_overrides(overrides)
        self.cfg = self._override_config(config, overrides)
        self.VALIDATOR.validate(self.cfg)
        width = cast(int, self.cfg.input_dim)
        slots = cast(int, self.cfg.max_slots)
        self.scorer = RowProjection(self.cfg.scorer_config, width, slots)
        self.mixing = (
            nn.Parameter(torch.eye(slots)) if self.cfg.mix_slots_flag else None
        )

    def forward(
        self,
        original: Tensor,
        processed: Tensor,
        positions: Tensor | None,
        state_type: type[LayerState],
    ) -> tuple[Tensor, Tensor | None]:
        self.VALIDATOR.validate_slot_inputs(self.cfg, original, processed, positions)
        logits, loss = self.scorer(original, state_type)
        count = processed.size(1)
        dtype = torch.float64 if processed.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=processed.device.type, enabled=False):
            gates = logits[..., :count].to(dtype).sigmoid()
            values = processed.to(dtype)
            if self.mixing is not None:
                values = self.mixing[:count, :count].to(dtype) @ values
            return (gates @ values).to(processed.dtype), loss
