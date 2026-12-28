from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.compression._methods import SuperTokenConfig, TokenMergeConfig
from emperor.compression._projection import RowProjection
from emperor.compression._validation import CompressionValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig


class SuperTokenValidator(CompressionValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        settings = config.method_or_default(SuperTokenConfig)
        cls.validate_temperature(settings.temperature)
        for field in ("neighbors", "refinement_iterations"):
            value = getattr(settings, field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"SUPER_TOKEN {field} must be a positive integer.")
        if settings.similarity_model_config is not None:
            layout = config.patch_layout
            assert layout is not None
            if (
                config.slot_budget == 1
                or layout.length - config.prefix_tokens == 1
                or settings.neighbors == 1
            ):
                raise ValueError(
                    "SUPER_TOKEN similarity_model_config needs at least two "
                    "patches, centers and neighbors."
                )
            RowProjection.VALIDATOR.validate_template(
                settings.similarity_model_config,
                config.feature_width,
                config.feature_width,
            )


class TokenMergeValidator(CompressionValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        settings = config.method_or_default(TokenMergeConfig)
        cls.validate_temperature(settings.temperature)
        RowProjection.VALIDATOR.validate_template(
            settings.similarity_model_config, config.feature_width, config.feature_width
        )
        if (
            settings.temperature is not None
            and settings.similarity_model_config is None
        ):
            raise ValueError(
                "TOKEN_MERGE temperature requires similarity_model_config."
            )
