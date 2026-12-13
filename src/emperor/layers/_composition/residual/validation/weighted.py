from __future__ import annotations

from torch import Tensor

from emperor.layers._composition.residual.validation.model import (
    ResidualModelValidator,
)
from emperor.layers._options import ActivationOptions


class _WeightedResidualValidationMixin:
    MODEL_VALIDATOR = ResidualModelValidator
    OPTIONAL_FIELDS = {"residual_dim", "model_config"}

    @classmethod
    def _validate_weighted_config(cls, config: object) -> None:
        cls.validate_required_fields(config)
        if not isinstance(config.coefficient_activation, ActivationOptions):
            raise TypeError(
                f"{type(config).__name__}.coefficient_activation must be an "
                "ActivationOptions value, got "
                f"{type(config.coefficient_activation).__name__}."
            )
        model_config = config.model_config
        if model_config is None:
            return
        from emperor.layers import LayerStackConfig
        from emperor.linears import LinearLayerConfig

        if isinstance(model_config, LayerStackConfig):
            cls.MODEL_VALIDATOR.validate_stack(
                model_config, owner_name=type(config).__name__, model_role="coefficient"
            )
        elif not isinstance(model_config, LinearLayerConfig):
            raise TypeError(
                f"{type(config).__name__}.model_config must be a "
                "LayerStackConfig or LinearLayerConfig when provided, "
                f"got {type(model_config).__name__}."
            )
        if config.residual_dim is None:
            raise TypeError(
                f"residual_dim must be int for {type(config).__name__} when "
                "model_config is provided, got NoneType."
            )

    @staticmethod
    def validate_raw_mix_coefficient(raw_mix_coefficient: Tensor | None) -> None:
        if raw_mix_coefficient is None:
            raise RuntimeError(
                "weighted residual requires either raw_weight or a coefficient model."
            )
