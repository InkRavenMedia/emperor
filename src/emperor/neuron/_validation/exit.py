from __future__ import annotations

import math
from typing import TYPE_CHECKING

from emperor.halting import HaltingConfig
from emperor.layers import LayerStack

if TYPE_CHECKING:
    from emperor.neuron._exit import WeightedReadinessVoteConfig


class ExitPolicyValidator:
    @staticmethod
    def validate_rounds(name: str, rounds: int, max_steps: int) -> None:
        if type(rounds) is not int or not 1 <= rounds <= max_steps + 1:
            raise ValueError(f"{name} must be an integer from 1 through max_steps + 1.")

    @classmethod
    def validate_readiness_vote(
        cls, config: WeightedReadinessVoteConfig, max_steps: int, width: int | None
    ) -> None:
        cls.validate_rounds("min_rounds", config.min_rounds, max_steps)
        cls.validate_positive_weight("threshold", config.threshold)
        if config.threshold > 1:
            raise ValueError("threshold must not exceed 1.")
        cls.validate_positive_weight("target_threshold", config.target_threshold)
        cls.validate_positive_weight("loss_weight", config.loss_weight)
        if type(config.shared_summary_flag) is not bool:
            raise TypeError("shared_summary_flag must be a bool.")
        if config.model_config is not None:
            HaltingConfig.scalar_gate_stack(config.model_config, width)

    @staticmethod
    def validate_positive_weight(name: str, value: float) -> None:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number.")

    @staticmethod
    def validate_readiness_stack(stack: object) -> None:
        if not isinstance(stack, LayerStack):
            raise TypeError("A readiness model must build a LayerStack.")
