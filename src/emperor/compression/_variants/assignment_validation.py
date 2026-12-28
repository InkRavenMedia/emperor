from __future__ import annotations

import math
from typing import TYPE_CHECKING

from emperor.compression._methods import OptimalTransportConfig, SoftClusterConfig
from emperor.compression._projection import RowProjection
from emperor.compression._validation import CompressionValidator
from emperor.linears import LinearLayerConfig

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig


class AssignmentValidator(CompressionValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        settings = config.settings
        if isinstance(settings, (SoftClusterConfig, OptimalTransportConfig)):
            cls.validate_temperature(settings.temperature)
        if isinstance(config.scorer_config, LinearLayerConfig):
            cls.validate_scorer(
                config.scorer_config, config.feature_width, config.slot_budget
            )
        RowProjection.VALIDATOR.validate_template(
            config.resolved_scorer, config.feature_width, config.slot_budget
        )


class TransportValidator(AssignmentValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        super().validate_method(config)
        settings = config.method_or_default(OptimalTransportConfig)
        if settings.iterations is not None and (
            type(settings.iterations) is not int or settings.iterations < 1
        ):
            raise ValueError("Sinkhorn iterations must be a positive integer.")
        tolerance = settings.tolerance
        if tolerance is not None and (
            type(tolerance) not in (int, float)
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("Sinkhorn tolerance must be finite and nonnegative.")
