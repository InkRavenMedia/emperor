from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, cast

from torch import nn

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.predictive_correction.config import (
    PredictiveCorrectionRecurrentConfig,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
    from emperor.layers._state import LayerState


class PredictiveCorrectionValidator(ReasoningValidator):
    CONFIG = PredictiveCorrectionRecurrentConfig
    OPTIONAL_ROLES = (
        "upper_block_config",
        "lower_predictor_config",
        "upper_predictor_config",
    )
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, *OPTIONAL_ROLES}
    PROJECTION_VALIDATOR = RecurrentProjectionValidator

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(PredictiveCorrectionRecurrentConfig, cfg)
        cls.ITERATION_VALIDATOR.validate_positive_integer(
            "max_level_elements", config.max_level_elements
        )
        width = cast(int, config.output_dim)
        if width * width > cast(int, config.max_level_elements):
            raise ValueError("Predictor dimensions exceed max_level_elements.")
        for key in (
            "lower_feedforward_weight",
            "upper_feedforward_weight",
            "feedback_weight",
            "lower_step_size",
            "upper_step_size",
        ):
            value = getattr(config, key)
            cls.validate_finite(key, value)
            if value < 0:
                raise ValueError(f"{key} must be nonnegative.")
        if (
            cast(float, config.lower_feedforward_weight)
            + cast(float, config.feedback_weight)
            > 1
        ):
            raise ValueError(
                "lower_feedforward_weight plus feedback_weight must be at most one."
            )
        if cast(float, config.upper_feedforward_weight) > 1:
            raise ValueError("upper_feedforward_weight must be at most one.")
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "A history-dependent residual would mix the two predictive levels."
            )
        for key in cls.OPTIONAL_ROLES:
            role = getattr(config, key)
            if role is not None:
                try:
                    cls.PROJECTION_VALIDATOR.validate_template(role, width, width)
                except (TypeError, ValueError) as error:
                    raise type(error)(f"{key}: {error}") from error
        for visit in ConfigurationVisit.walk(config, "predictive_correction"):
            cls.validate_processor(visit)

    @staticmethod
    def validate_processor(visit: ConfigurationVisit) -> None:
        if getattr(visit.config, "causal_attention_mask_flag", False) or hasattr(
            visit.config, "cross_attention_config"
        ):
            raise ValueError(
                f"{visit.path} uses causal or decoder context. Predictive correction requires full context."
            )
        for name in (
            "compression_config",
            "memory_config",
            "sequence_expansion_config",
            "grouping_config",
            "test_time_training_learning_rate",
        ):
            if getattr(visit.config, name, None) is not None:
                raise ValueError(
                    f"Disable {visit.path}.{name} to preserve clamped evidence and independent levels."
                )
        if getattr(visit.config, "capacity_factor", None):
            raise ValueError(
                f"{visit.path}.capacity_factor can couple reconstruction errors across examples."
            )

    @staticmethod
    def validate_roles(*roles: nn.Module) -> None:
        for first, second in combinations(roles, 2):
            if first is second or not set(first.parameters()).isdisjoint(
                second.parameters()
            ):
                raise ValueError(
                    "Each predictive encoder and predictor must have independent parameters."
                )

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        super().validate_state(state, expected_feature_dim)
        hidden = cast("LayerState", state).hidden
        if (
            hidden.ndim not in (2, 3)
            or hidden.numel() == 0
            or not hidden.is_floating_point()
        ):
            raise ValueError(
                "Predictive correction requires nonempty floating vectors or sequences."
            )

    @staticmethod
    def validate_layout(
        hidden: Tensor, padding: Tensor | None, causal: bool, maximum: int
    ) -> None:
        if hidden.numel() > maximum:
            raise ValueError("One prediction level exceeds max_level_elements.")
        if causal:
            raise ValueError("Predictive correction cannot preserve causal visibility.")
        if padding is not None and padding.device != hidden.device:
            raise ValueError(
                "Predictive correction requires padding and inputs on the same device."
            )

    @staticmethod
    def validate_error(error: Tensor) -> None:
        if not error.requires_grad:
            raise ValueError(
                "A predictor must be differentiable in the level it decodes."
            )
        if not error.isfinite():
            raise FloatingPointError("Non-finite local prediction error.")

    @staticmethod
    def validate_gradient(gradient: Tensor | None) -> None:
        if gradient is None:
            raise ValueError("A predictor must depend on its own level.")
        if not gradient.isfinite().all():
            raise FloatingPointError("Non-finite local prediction gradient.")

    @staticmethod
    def validate_level(level: Tensor, reference: Tensor) -> None:
        if (
            level.shape != reference.shape
            or level.device != reference.device
            or level.dtype != reference.dtype
        ):
            raise ValueError(
                "Both predictive levels must preserve shape, dtype and device."
            )
        if not level.isfinite().all():
            raise FloatingPointError("Non-finite values in a predictive level.")
