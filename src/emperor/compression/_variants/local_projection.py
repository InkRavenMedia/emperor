from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.compression._methods import LocalProjectionConfig
from emperor.compression._projection import RowProjection
from emperor.compression._slots import SlotCompression
from emperor.compression._variants.local_groups import LocalGroups
from emperor.compression._variants.local_validation import LocalProjectionValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class LocalProjectionCompression(SlotCompression):
    """Pack neighboring vectors into rows and learn independent read and write maps."""

    METHOD_CONFIG = LocalProjectionConfig
    VALIDATOR = LocalProjectionValidator

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        settings = self.cfg.method_or_default(LocalProjectionConfig)
        self.group_size = settings.group_size
        self.capacity = settings.capacity(self.cfg)
        packed_width = self.capacity * self.feature_width
        self.compression_model = RowProjection(
            settings.compression_model_config, packed_width, self.feature_width
        )
        if self.use_native_decoder:
            self.decompression_model = RowProjection(
                settings.decompression_model_config, self.feature_width, packed_width
            )

    def _pool(
        self, tokens: Tensor, state_type: type[LayerState], batch_size: int
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if self.group_size is not None:
            self.VALIDATOR.validate_local_size(
                self.group_size, tokens.size(1), self.slot_budget
            )
        groups = LocalGroups.for_tokens(tokens, self.slot_budget, self.group_size)
        packed, indices = groups.pack(tokens, self.capacity)
        slots, loss = self.compression_model(
            packed.flatten(2), state_type, batch_size=batch_size
        )
        slots = self._projection.block_input(self.compression_model.model, slots)
        return slots, loss, indices if self.use_native_decoder else None

    def _expand(
        self,
        slots: Tensor,
        context: object,
        state_type: type[LayerState],
        batch_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        expanded, loss = self.decompression_model(
            slots, state_type, batch_size=batch_size
        )
        rows = expanded.reshape(
            slots.size(0), slots.size(1) * self.capacity, self.feature_width
        )
        return rows.index_select(1, cast(Tensor, context)), loss
