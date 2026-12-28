from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor.compression._methods import LocalPoolConfig, LocalProjectionConfig
from emperor.compression._options import (
    CompressionAxisOptions,
    LocalPoolOptions,
    RestorationOptions,
)
from emperor.compression._projection import RowProjection
from emperor.compression._validation import CompressionValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig


class LocalGroupValidator(CompressionValidator):
    @classmethod
    def validate_group_size(
        cls, config: CompressionConfig, group_size: int | None
    ) -> None:
        if group_size is None:
            return
        length = (
            config.input_dim
            if config.axis is CompressionAxisOptions.FEATURE
            else config.sequence_length
        )
        cls.validate_local_size(group_size, length, config.slot_budget)
        if (
            config.axis is CompressionAxisOptions.FEATURE
            or config.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
        ) and config.compressed_length(length) != config.max_slots:
            raise ValueError(
                "FEATURE and PRESERVE_AND_APPEND need group_size to produce exactly max_slots groups."
            )


class LocalPoolValidator(LocalGroupValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        settings = config.method_or_default(LocalPoolConfig)
        cls.validate_group_size(config, settings.group_size)
        if settings.pooling is not None and not isinstance(
            cast(object, settings.pooling), LocalPoolOptions
        ):
            raise TypeError("pooling requires a LocalPoolOptions member.")
        if (
            settings.interpolation_flag is not None
            and type(settings.interpolation_flag) is not bool
        ):
            raise TypeError("interpolation_flag must be a bool.")
        if settings.interpolation_flag and not config.use_native_decoder:
            raise ValueError(
                "interpolation_flag requires native LOCAL_POOL restoration."
            )


class LocalProjectionValidator(LocalGroupValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        settings = config.method_or_default(LocalProjectionConfig)
        cls.validate_group_size(config, settings.group_size)
        if (
            settings.decompression_model_config is not None
            and not config.use_native_decoder
        ):
            raise ValueError(
                "decompression_model_config requires native LOCAL_PROJECTION restoration."
            )
        packed_width = settings.capacity(config) * config.feature_width
        RowProjection.VALIDATOR.validate_template(
            settings.compression_model_config, packed_width, config.feature_width
        )
        RowProjection.VALIDATOR.validate_template(
            settings.decompression_model_config, config.feature_width, packed_width
        )
