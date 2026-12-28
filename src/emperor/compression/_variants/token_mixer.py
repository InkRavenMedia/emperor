from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

from emperor.compression._base import Compression
from emperor.compression._options import CompressionAxisOptions, RestorationOptions

if TYPE_CHECKING:
    from torch import Tensor, nn

    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class TokenMixerCompression(Compression):
    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        self.__width = (
            cast(int, self.cfg.sequence_length)
            if self.axis is CompressionAxisOptions.SEQUENCE
            else self.input_dim
        )
        compress = self._projection.prepare(
            self.cfg.compression_model_config, self.__width, self.max_slots
        )
        append = self.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
        restore = None
        if append:
            restore = self._prepare_generator()
        elif self.use_native_decoder:
            restore = self._projection.prepare(
                self.cfg.decompression_model_config, self.max_slots, self.__width
            )
        self._projection.bind_channel_sharing(compress, restore)
        self.compression_model = compress.build()
        self.__batch_compression = self._projection.can_batch(self.compression_model)
        self._build_restoration(restore if append else None)
        if not append and restore is not None:
            self.decompression_model = restore.build()
            self.__batch_decompression = self._projection.can_batch(
                self.decompression_model
            )

    def _per_image_models(self) -> Iterable[nn.Module]:
        yield from super()._per_image_models()
        yield self.compression_model
        if self.use_native_decoder:
            yield self.decompression_model

    def _compress(
        self, hidden: Tensor, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None, object]:
        slots, loss = self._projection.project(
            self.compression_model,
            hidden,
            self.max_slots,
            state_type,
            self.__batch_compression,
        )
        slots = self._projection.block_input(self.compression_model, slots)
        return slots, loss, None

    def _decompress(
        self, hidden: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None]:
        return self._projection.project(
            self.decompression_model,
            hidden,
            self.__width,
            state_type,
            self.__batch_decompression,
        )
