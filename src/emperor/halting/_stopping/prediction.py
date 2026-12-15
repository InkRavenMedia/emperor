from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, kw_only=True)
class PredictionConfig(ABC):
    min_steps: int = 1

    def __post_init__(self) -> None:
        if type(self.min_steps) is not int or self.min_steps < 1:
            raise ValueError("min_steps must be a positive integer.")

    @staticmethod
    def validate_threshold(value: float) -> None:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Expected a finite nonnegative threshold.")

    def start(self) -> PredictionHistory:
        return PredictionHistory(self)

    @abstractmethod
    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor: ...


class PredictionHistory:
    streak: Tensor
    threshold: Tensor

    def __init__(self, policy: PredictionConfig) -> None:
        self.policy = policy
        self.step = 0
        self.divergences: tuple[Tensor, ...] = ()
        self.previous: Tensor | None = None
        self.halted: Tensor | None = None

    @staticmethod
    def distribution(logits: Tensor) -> Tensor:
        if logits.ndim < 2 or logits.size(-1) < 2 or not logits.is_floating_point():
            raise ValueError("Expected floating logits over at least two classes.")
        if (
            not (logits.isfinite() | logits.isneginf()).all()
            or not logits.isfinite().any(-1).all()
        ):
            raise ValueError("Each row needs finite logits or masked classes (-inf).")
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
        if logits.ndim != 2:
            raise ValueError("Expected one class vector per sample.")
        if isinstance(self.policy, DynamicConfidenceConfig):
            if not logits.is_floating_point():
                raise ValueError("Expected floating logits.")
            logits = logits.to(torch.float64)
            logits = (logits - logits.amax(-1, keepdim=True)) / self.policy.scale
        current = self.distribution(logits)
        if self.previous is not None and (
            current.shape != self.previous.shape
            or current.device != self.previous.device
        ):
            raise ValueError("Incompatible prediction history.")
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
        if type(self.agreement_steps) is not int or self.agreement_steps < 2:
            raise ValueError("agreement_steps must be an integer of at least two.")
        for value in (self.initial_threshold, self.discount, self.smoothing):
            self.validate_threshold(value)
            if value > 1:
                raise ValueError("CATE parameters must be in [0,1].")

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
        self.validate_threshold(self.scale)
        self.validate_threshold(self.threshold)
        if self.scale == 0 or self.threshold > 1:
            raise ValueError("Expected positive scale and threshold in [0,1].")

    def ready(self, history: PredictionHistory, current: Tensor) -> Tensor:
        return current.amax(-1).exp() > self.threshold


@dataclass(frozen=True)
class AnswerConvergenceConfig(PredictionConfig):
    confidence_threshold: float = 0.995
    js_threshold: float = 0.05
    window: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_threshold(self.confidence_threshold)
        self.validate_threshold(self.js_threshold)
        if (
            self.confidence_threshold > 1
            or type(self.window) is not int
            or self.window < 2
        ):
            raise ValueError("Expected probability threshold and at least two answers.")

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
