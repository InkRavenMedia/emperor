from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from ..prediction import (
        AnswerConvergenceConfig,
        CATEConfig,
        DynamicConfidenceConfig,
    )


class StoppingThresholdValidationMixin:
    @staticmethod
    def validate_minimum_steps(min_steps: int) -> None:
        if type(min_steps) is not int or min_steps < 1:
            raise ValueError("min_steps must be a positive integer.")

    @staticmethod
    def validate_threshold(value: float) -> None:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Expected a finite nonnegative threshold.")

    @staticmethod
    def validate_positive_threshold(value: float, name: str) -> None:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} threshold must be positive and finite.")


class PredictionConfigValidator(StoppingThresholdValidationMixin):
    @classmethod
    def validate_cate_parameters(cls, config: CATEConfig) -> None:
        if type(config.agreement_steps) is not int or config.agreement_steps < 2:
            raise ValueError("agreement_steps must be an integer of at least two.")
        for value in (config.initial_threshold, config.discount, config.smoothing):
            cls.validate_threshold(value)
            if value > 1:
                raise ValueError("CATE parameters must be in [0,1].")

    @classmethod
    def validate_dynamic_confidence(cls, config: DynamicConfidenceConfig) -> None:
        cls.validate_threshold(config.scale)
        cls.validate_threshold(config.threshold)
        if config.scale == 0 or config.threshold > 1:
            raise ValueError("Expected positive scale and threshold in [0,1].")

    @classmethod
    def validate_answer_convergence(cls, config: AnswerConvergenceConfig) -> None:
        cls.validate_threshold(config.confidence_threshold)
        cls.validate_threshold(config.js_threshold)
        if (
            config.confidence_threshold > 1
            or type(config.window) is not int
            or config.window < 2
        ):
            raise ValueError("Expected probability threshold and at least two answers.")


class PredictionHistoryValidator:
    @staticmethod
    def validate_distribution_logits(logits: Tensor) -> None:
        if logits.ndim < 2 or logits.size(-1) < 2 or not logits.is_floating_point():
            raise ValueError("Expected floating logits over at least two classes.")
        finite = logits.isfinite()
        if not (finite | logits.isneginf()).all() or not finite.any(-1).all():
            raise ValueError("Each row needs finite logits or masked classes (-inf).")

    @staticmethod
    def validate_sample_logits(logits: Tensor) -> None:
        if logits.ndim != 2:
            raise ValueError("Expected one class vector per sample.")

    @staticmethod
    def validate_dynamic_logits(logits: Tensor) -> None:
        if not logits.is_floating_point():
            raise ValueError("Expected floating logits.")

    @staticmethod
    def validate_prediction_history(previous: Tensor | None, current: Tensor) -> None:
        if previous is not None and (
            current.shape != previous.shape or current.device != previous.device
        ):
            raise ValueError("Incompatible prediction history.")
