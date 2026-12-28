from __future__ import annotations

import math
from abc import abstractmethod
from numbers import Real
from typing import ClassVar

from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
from emperor.layers._composition.recurrent.validation.standard import (
    RecurrentLayerValidator,
)


class ReasoningValidator(RecurrentLayerValidator):
    SUPPORTS_CAUSAL: ClassVar[bool] = False
    CONFIG: ClassVar[type[RecurrentLayerConfig]]

    @classmethod
    def validate_config(cls, cfg: RecurrentLayerConfig) -> None:
        if not isinstance(cfg, cls.CONFIG):
            raise TypeError(f"Expected {cls.CONFIG.__name__}.")
        config = cfg.with_defaults()
        super().validate_config(config)
        for key in ("input_dim", "output_dim", "max_steps"):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        if config.reinject_original_hidden_flag:
            raise ValueError(
                f"{cls.CONFIG.__name__} owns input conditioning. "
                "Disable reinject_original_hidden_flag."
            )
        cls._validate_reasoning(config)

    @classmethod
    @abstractmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        pass

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        cls._validate_variant_state(state, expected_feature_dim, cls.CONFIG.__name__)
        if not cls.SUPPORTS_CAUSAL and (
            hasattr(state, "target_attention_mask")
            or getattr(state, "causal_prefix_flag", False)
        ):
            raise ValueError(
                f"{cls.CONFIG.__name__} requires full context and cannot accept a causal decoder."
            )

    @staticmethod
    def validate_finite(name: str, value: object) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite real number.")
