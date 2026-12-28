from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.energy_descent.config import (
    EnergyDescentRecurrentConfig,
)

if TYPE_CHECKING:
    from torch import Tensor

    from emperor._validation import RecurrentSequenceLayout
    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


class EnergyDescentValidator(ReasoningValidator):
    CONFIG = EnergyDescentRecurrentConfig
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, "energy_head_config"}
    PROJECTION_VALIDATOR = RecurrentProjectionValidator

    @classmethod
    def validate_config(cls, cfg: RecurrentLayerConfig) -> None:
        super().validate_config(cfg)
        config = cast(EnergyDescentRecurrentConfig, cfg)
        cls._validate_initialization_standard_deviation(
            config.initialization_standard_deviation
        )
        for name in ("step_size", "rms_epsilon", "noise_scale"):
            value = getattr(config, name)
            cls.validate_finite(name, value)
            if value < 0 or (name != "noise_scale" and value == 0):
                raise ValueError(
                    f"{name} must be positive. Only noise_scale may be zero."
                )
        if type(config.projection_over_sequence_flag) is not bool:
            raise TypeError("projection_over_sequence_flag must be a boolean.")
        if config.energy_head_config is not None:
            try:
                cls.PROJECTION_VALIDATOR.validate_template(
                    config.energy_head_config, cast(int, config.output_dim), 1
                )
            except (TypeError, ValueError) as error:
                raise type(error)(f"energy_head_config: {error}") from error
        for visit in ConfigurationVisit.walk(config, "energy_descent"):
            if getattr(visit.config, "causal_attention_mask_flag", False):
                raise ValueError(
                    f"{visit.path} uses causal attention. Energy gradients require full context."
                )

    @staticmethod
    def validate_layout(layout: RecurrentSequenceLayout) -> None:
        if layout.requires_prefixes(implicit_causal=False):
            raise ValueError(
                "Energy gradients require full context and can leak future tokens through a causal mask."
            )

    @staticmethod
    def validate_energy(energy: Tensor, hidden: Tensor, features: Tensor) -> None:
        if hidden.shape != features.shape:
            raise ValueError("The energy block must preserve all latent sites.")
        if not energy.requires_grad:
            raise ValueError(
                "The scalar energy must be differentiable in the latent state."
            )
        if not torch.isfinite(energy):
            raise FloatingPointError("Non-finite scalar energy.")

    @staticmethod
    def validate_gradient(gradient: Tensor | None) -> None:
        if gradient is None:
            raise ValueError("The scalar energy must depend on the latent state.")
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Non-finite state gradient during energy descent.")
