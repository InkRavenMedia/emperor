from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor

from ._validation.prediction import (
    PredictionConfigValidator,
    PredictionHistoryValidator,
)


@dataclass(frozen=True, kw_only=True)
class PredictionConfig(ABC):
    VALIDATOR = PredictionConfigValidator

    min_steps: int = 1

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_minimum_steps(self.min_steps)

    @classmethod
    def validate_threshold(cls, value: float) -> None:
        cls.VALIDATOR.validate_threshold(value)

    def start(self) -> PredictionHistory:
        return PredictionHistory(self)

    @abstractmethod
    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor: ...


class PredictionHistory:
    VALIDATOR = PredictionHistoryValidator

    streak: Tensor
    threshold: Tensor

    def __init__(self, policy: PredictionConfig) -> None:
        self.policy = policy
        self.step = 0
        self.divergences: tuple[Tensor, ...] = ()
        self.previous: Tensor | None = None
        self.halted: Tensor | None = None

    @classmethod
    def distribution(cls, logits: Tensor) -> Tensor:
        cls.VALIDATOR.validate_distribution_logits(logits)
        return logits.to(
            torch.float64 if logits.dtype == torch.float64 else torch.float32
        ).log_softmax(-1)

    @staticmethod
    def divergence(source: Tensor, target: Tensor) -> Tensor:
        mass = source.exp()
        return (mass * (source - target).masked_fill(mass == 0, 0)).sum(-1).clamp_min(0)

    @staticmethod
    def entropy(log_probs: Tensor) -> Tensor:
        return -(log_probs.exp() * log_probs.masked_fill(log_probs.isneginf(), 0)).sum(
            -1
        )

    @torch.no_grad()
    def observe(self, logits: Tensor) -> Tensor:
        self.VALIDATOR.validate_sample_logits(logits)
        if isinstance(self.policy, DynamicConfidenceConfig):
            self.VALIDATOR.validate_dynamic_logits(logits)
            logits = logits.to(torch.float64)
            logits = (logits - logits.amax(-1, keepdim=True)) / self.policy.scale
        current = self.distribution(logits)
        self.VALIDATOR.validate_prediction_history(self.previous, current)
        self.step += 1
        ready = self.policy.ready(self, current) & (self.step >= self.policy.min_steps)
        self.previous = current
        self.halted = ready if self.halted is None else self.halted | ready
        return self.halted.clone()


@dataclass(frozen=True)
class ConfidenceStabilityConfig(PredictionConfig):
    entropy_threshold: float = 3.0
    kl_threshold: float = 0.01

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_threshold(self.entropy_threshold)
        self.validate_threshold(self.kl_threshold)

    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor:
        if history.previous is None:
            return current.new_zeros(current.shape[:-1], dtype=torch.bool)
        confident = history.entropy(current) < self.entropy_threshold
        stable = history.divergence(current, history.previous) < self.kl_threshold
        return confident & stable


@dataclass(frozen=True)
class RavenConfig(PredictionConfig):
    kl_threshold: float = 0.0005

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_threshold(self.kl_threshold)

    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor:
        prior = history.previous
        if prior is None:
            prior = torch.full_like(current, -math.log(current.size(-1)))
        return history.divergence(prior, current) < self.kl_threshold


@dataclass(frozen=True)
class CATEConfig(PredictionConfig):
    initial_threshold: float = 0.999
    agreement_steps: int = 4
    discount: float = 0.95
    smoothing: float = 0.3

    def __post_init__(self) -> None:
        super().__post_init__()
        self.VALIDATOR.validate_cate_parameters(self)

    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor:
        confidence, label = current.exp().max(-1)
        if history.previous is None:
            history.streak = torch.ones_like(label)
            history.threshold = torch.full_like(confidence, self.initial_threshold)
        else:
            history.streak = torch.where(
                history.previous.argmax(-1) == label, history.streak + 1, 1
            )
        history.threshold = (
            1 - self.smoothing
        ) * history.threshold + self.smoothing * confidence
        agreement = (
            (history.streak - 1)
            .to(current.dtype)
            .div(self.agreement_steps - 1)
            .clamp_max(1)
        )
        return confidence >= history.threshold * (1 - (1 - self.discount) * agreement)


@dataclass(frozen=True)
class DynamicConfidenceConfig(PredictionConfig):
    scale: float
    threshold: float

    def __post_init__(self) -> None:
        super().__post_init__()
        self.VALIDATOR.validate_dynamic_confidence(self)

    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor:
        return current.amax(-1).exp() > self.threshold


@dataclass(frozen=True)
class AnswerConvergenceConfig(PredictionConfig):
    confidence_threshold: float = 0.995
    js_threshold: float = 0.05
    window: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        self.VALIDATOR.validate_answer_convergence(self)

    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor:
        prior = history.previous
        if prior is not None:
            midpoint = torch.where(
                current == prior, current, torch.logaddexp(current, prior) - math.log(2)
            )
            js = (
                history.divergence(current, midpoint)
                + history.divergence(prior, midpoint)
            ) / 2
            history.divergences = (*history.divergences, js)[1 - self.window :]
        if len(history.divergences) < self.window - 1:
            return current.new_zeros(current.shape[:-1], dtype=torch.bool)
        return (current.amax(-1).exp() >= self.confidence_threshold) & (
            torch.stack(history.divergences).mean(0) <= self.js_threshold
        )
