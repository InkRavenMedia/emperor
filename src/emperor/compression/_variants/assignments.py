from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.compression._methods import OptimalTransportConfig, SoftClusterConfig
from emperor.compression._projection import RowProjection
from emperor.compression._slots import SlotCompression
from emperor.compression._variants.assignment_validation import AssignmentValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class AssignmentCompression(SlotCompression):
    """Pool and redistribute a call-local plan over valid tokens and slots."""

    VALIDATOR = AssignmentValidator

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        settings = cast(
            SoftClusterConfig | OptimalTransportConfig | None, self.cfg.method_config
        )
        self.temperature = (
            settings.temperature
            if settings and settings.temperature is not None
            else 1.0
        )
        template = self.cfg.scorer_config
        self.scorer = RowProjection(
            settings.scorer_config
            if settings and settings.scorer_config is not None
            else template,
            self.feature_width,
            self.slot_budget,
        )

    @abstractmethod
    def _log_plan(self, scores: Tensor) -> Tensor:
        pass

    def _pool(
        self, tokens: Tensor, state_type: type[LayerState], batch_size: int
    ) -> tuple[Tensor, Tensor | None, object]:
        logits, loss = self.scorer(tokens, state_type, batch_size=batch_size)
        count = min(tokens.size(1), self.slot_budget)
        dtype = torch.float64 if tokens.dtype == torch.float64 else torch.float32
        scale = self._temperature(self.temperature, logits)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            # A half-precision scorer or the temperature division can overflow an
            # entire column. Leave headroom for differences of extreme scores.
            limit = torch.finfo(dtype).max / 4
            scores = logits[..., :count].to(dtype) / scale
            plan = self._log_plan(scores.clamp(-limit, limit))
            # Normalize columns in log space even when an entire slot has tiny mass.
            pooled = plan.softmax(dim=1).transpose(1, 2) @ tokens.to(dtype)
            restore = plan.softmax(dim=2) if self.use_native_decoder else None
        return pooled.to(tokens.dtype), loss, restore

    def _expand(
        self,
        slots: Tensor,
        context: object,
        state_type: type[LayerState],
        batch_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        weights = cast(Tensor, context)
        with torch.autocast(device_type=slots.device.type, enabled=False):
            return (weights @ slots.to(weights.dtype)).to(slots.dtype), None
