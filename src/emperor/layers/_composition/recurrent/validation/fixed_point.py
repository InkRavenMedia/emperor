from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.fixed_point.config import (
    DampedFixedPointSolverConfig,
    FixedPointRecurrentConfig,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from torch import Tensor


class FixedPointValidator(ReasoningValidator):
    CONFIG = FixedPointRecurrentConfig
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, "solver_config"}

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(FixedPointRecurrentConfig, cfg)
        cls._validate_initialization_standard_deviation(
            config.initialization_standard_deviation
        )
        if config.solver_config is not None:
            cls.validate_solver(config.solver_config)
        if config.stopping_config is not None or config.halting_config is not None:
            raise ValueError(
                "The fixed-point solver controls stopping. Disable halting and stopping_config."
            )
        if config.smooth_iteration_growth_flag:
            raise ValueError(
                "Disable smooth iteration growth for a single fixed-point solve."
            )
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "An outer attention residual depends on probe history and cannot define a fixed map."
            )
        for visit in ConfigurationVisit.walk(config, "fixed_point"):
            if getattr(visit.config, "causal_attention_mask_flag", False):
                raise ValueError(
                    "Fixed-point per-example stopping cannot be used with causal attention."
                )
            if getattr(visit.config, "memory_config", None) is not None:
                raise ValueError(
                    f"{visit.path}.memory_config changes the map between fixed-point probes."
                )

    @classmethod
    def validate_solver(cls, policy: object) -> None:
        if not isinstance(policy, DampedFixedPointSolverConfig):
            raise TypeError("solver_config must be a DampedFixedPointSolverConfig.")
        policy = policy.with_recurrent_defaults()
        cls.ITERATION_VALIDATOR.validate_positive_integer("patience", policy.patience)
        if type(policy.tokenwise_residual_flag) is not bool:
            raise TypeError("tokenwise_residual_flag must be a boolean.")
        for key in (
            "damping",
            "training_decay",
            "evaluation_decay",
            "minimum_damping",
            "tolerance",
            "epsilon",
        ):
            value = getattr(policy, key)
            cls.validate_finite(key, value)
            if (
                key in ("damping", "training_decay", "evaluation_decay")
                and not 0 < value <= 1
            ):
                raise ValueError(f"{key} must be in (0, 1].")
            if value < 0 or (key == "epsilon" and value == 0):
                raise ValueError(
                    f"{key} must be nonnegative and epsilon must be positive."
                )
        if cast(float, policy.minimum_damping) >= cast(float, policy.damping):
            raise ValueError("minimum_damping must be smaller than damping.")

    @staticmethod
    def validate_causality(causal: bool) -> None:
        if causal:
            raise ValueError(
                "Per-example fixed-point stopping requires noncausal input. Remove causal masking."
            )

    @staticmethod
    def validate_repeatable(module: nn.Module) -> None:
        for child in module.modules():
            if (
                child.training
                and isinstance(
                    child,
                    (
                        nn.Dropout,
                        nn.Dropout1d,
                        nn.Dropout2d,
                        nn.Dropout3d,
                        nn.AlphaDropout,
                        nn.FeatureAlphaDropout,
                    ),
                )
                and child.p > 0
            ):
                raise ValueError(
                    "Fixed-point training requires a repeatable map. Set dropout_probability to 0 or switch to eval()."
                )

    @staticmethod
    def validate_proposal(previous: Tensor, proposal: Tensor) -> None:
        if previous.shape != proposal.shape:
            raise ValueError(
                "Fixed-point probes must preserve token layout and feature width."
            )
        if not torch.isfinite(proposal).all():
            raise FloatingPointError("Non-finite fixed-point proposal.")

    @staticmethod
    def validate_residual(residual: Tensor) -> None:
        if not torch.isfinite(residual).all():
            raise FloatingPointError("Non-finite fixed-point residual.")
