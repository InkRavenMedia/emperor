from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.compression._methods import DynamicChunkConfig
from emperor.compression._projection import RowProjection
from emperor.compression._validation import CompressionValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig


class DynamicChunkValidator(CompressionValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        settings = config.method_or_default(DynamicChunkConfig)
        cls.validate_temperature(settings.temperature)
        if settings.threshold is not None and (
            type(settings.threshold) not in (int, float)
            or not 0 <= settings.threshold <= 1
        ):
            raise ValueError("Boundary threshold must lie between 0 and 1.")
        RowProjection.VALIDATOR.validate_template(
            settings.boundary_model_config, config.feature_width, 1
        )
