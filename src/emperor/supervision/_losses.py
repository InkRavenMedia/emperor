"""Stateless supervision criteria. Only the final feature or class axis is reduced."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from enum import member
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor

from emperor.config import BaseOptions, ConfigBase, optional_field
from emperor.supervision._validation.loss import LossValidator

if TYPE_CHECKING:
    vector_norm: Callable[[Tensor, int, int], Tensor]
else:
    from torch.linalg import vector_norm


class CosineMetric:
    @staticmethod
    def similarity(first: Tensor, second: Tensor) -> Tensor:
        # Clamp each norm in the gradient graph as well as in the forward pass.
        # The floor keeps the derivative at a zero vector in FP16 range.
        left = F.normalize(first, dim=-1, eps=1.0e-4)
        right = F.normalize(second, dim=-1, eps=1.0e-4)
        return (left * right).sum(-1)


class _LossFunctions:
    @staticmethod
    def l1(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        return (prediction - target).abs().mean(dim=-1)

    @staticmethod
    def mse(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        return (prediction - target).square().mean(dim=-1)

    @staticmethod
    def smooth_l1(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        beta = 1.0 if cfg.beta is None else cfg.beta
        errors = F.smooth_l1_loss(prediction, target, reduction="none", beta=beta)
        return errors.mean(dim=-1)

    @staticmethod
    def huber(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        delta = 1.0 if cfg.delta is None else cfg.delta
        errors = F.huber_loss(prediction, target, reduction="none", delta=delta)
        return errors.mean(dim=-1)

    @staticmethod
    def cosine(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        similarity = CosineMetric.similarity(prediction, target)
        return (1 - similarity).clamp_min(0)

    @staticmethod
    def euclidean(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        return vector_norm(prediction - target, 2, -1)

    @staticmethod
    def log_cosh(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        error = prediction - target
        # cosh²(x) = 1 + sinh²(x) avoids cancellation near zero. Limit
        # sinh's argument even where the logarithmic branch will be selected.
        small = 0.5 * torch.log1p(error.clamp(-1, 1).sinh().square())
        large = torch.logaddexp(error, -error) - math.log(2)
        return torch.where(error.abs() < 1, small, large).mean(dim=-1)

    @staticmethod
    def _kl(log_p: Tensor, log_q: Tensor) -> Tensor:
        # Sum p log(p/q) + q - p. The last two terms sum to zero and
        # keep each summand nonnegative when logits are nearly equal.
        ratio = log_q - log_p
        p = log_p.exp()
        close = p * (torch.expm1(ratio.clamp_max(1)) - ratio)
        far = log_q.exp() - p * (ratio + 1)
        return torch.where(ratio <= 1, close, far).sum(dim=-1)

    @classmethod
    def kl_divergence(
        cls, prediction: Tensor, target: Tensor, cfg: LossConfig
    ) -> Tensor:
        temperature = 1.0 if cfg.temperature is None else cfg.temperature
        student = (prediction / temperature).log_softmax(dim=-1)
        teacher = (target / temperature).log_softmax(dim=-1)
        return cls._kl(teacher, student) * temperature**2

    @classmethod
    def js_divergence(
        cls, prediction: Tensor, target: Tensor, cfg: LossConfig
    ) -> Tensor:
        temperature = 1.0 if cfg.temperature is None else cfg.temperature
        student = (prediction / temperature).log_softmax(dim=-1)
        teacher = (target / temperature).log_softmax(dim=-1)
        log_mean = torch.logaddexp(student, teacher) - math.log(2)
        divergences = cls._kl(student, log_mean) + cls._kl(teacher, log_mean)
        return divergences * (0.5 * temperature**2)

    @staticmethod
    def cross_entropy(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        log_probs = prediction.log_softmax(dim=-1)
        return -log_probs.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def binary_cross_entropy(
        prediction: Tensor, target: Tensor, cfg: LossConfig
    ) -> Tensor:
        errors = F.binary_cross_entropy_with_logits(
            prediction, target, reduction="none"
        )
        return errors.mean(dim=-1)

    @staticmethod
    def margin_ranking(prediction: Tensor, target: Tensor, cfg: LossConfig) -> Tensor:
        margin = 1.0 if cfg.margin is None else cfg.margin
        return (margin - target * prediction).clamp_min(0).squeeze(-1)


class SupervisionLossOptions(BaseOptions):
    """Call an option directly with defaults, or select it inside a LossConfig."""

    L1 = member(_LossFunctions.l1)
    MSE = member(_LossFunctions.mse)
    SMOOTH_L1 = member(_LossFunctions.smooth_l1)
    HUBER = member(_LossFunctions.huber)
    COSINE = member(_LossFunctions.cosine)
    EUCLIDEAN = member(_LossFunctions.euclidean)
    LOG_COSH = member(_LossFunctions.log_cosh)
    KL_DIVERGENCE = member(_LossFunctions.kl_divergence)
    JS_DIVERGENCE = member(_LossFunctions.js_divergence)
    CROSS_ENTROPY = member(_LossFunctions.cross_entropy)
    BINARY_CROSS_ENTROPY = member(_LossFunctions.binary_cross_entropy)
    MARGIN_RANKING = member(_LossFunctions.margin_ranking)

    def __repr__(self) -> str:
        # Keep serialized experiment identities independent of function addresses.
        return f"{type(self).__name__}.{self.name}"

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        return LossConfig(option=self)(prediction, target)


@dataclass(kw_only=True)
class LossConfig(ConfigBase):
    """A single criterion or a weighted sum on a shared prediction and target.

    Inputs have shape (..., D). CROSS_ENTROPY takes integer labels of shape
    (...) for the final class axis. KL and JS take two sets of class logits.
    Binary targets are probabilities. Ranking uses scalar score differences
    and signed targets, both (..., 1). The caller owns eligibility, reduction
    over examples or positions, and any target detachment.
    """

    VALIDATOR = LossValidator

    option: SupervisionLossOptions | None = optional_field(
        "Single criterion. Defaults to the enclosing objective's selection."
    )
    terms: tuple[LossConfig, ...] | list[LossConfig] | None = optional_field(
        "Alternative to option. Sum compatible terms without normalizing their weights."
    )
    weight: float | None = optional_field(
        "Nonnegative multiplier inside terms only. Defaults to 1. Zero skips the term."
    )
    temperature: float | None = optional_field(
        "Positive KL or JS temperature for both logits. Scale divergence by T². Default 1."
    )
    beta: float | None = optional_field(
        "Smooth L1 threshold. Default 1. Zero gives the absolute error."
    )
    delta: float | None = optional_field("Positive Huber threshold. Default 1.")
    margin: float | None = optional_field(
        "Nonnegative gap required between ranked scores. Default 1."
    )

    @classmethod
    def resolve(
        cls,
        loss: SupervisionLossOptions | LossConfig | None,
        default: SupervisionLossOptions,
        *,
        location: str = "supervision.loss",
    ) -> LossConfig:
        effective = deepcopy(loss) if isinstance(loss, LossConfig) else cls(option=loss)
        if isinstance(effective.terms, list):
            effective.terms = tuple(effective.terms)
        if effective.terms is None and effective.option is None:
            effective.option = default
        effective.VALIDATOR.validate_config(effective, location=location)
        return effective

    @property
    def options(self) -> tuple[SupervisionLossOptions, ...]:
        return tuple(
            term.option
            for term in self.terms or (self,)
            if term.option is not None and term.weight != 0
        )

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        self.VALIDATOR.validate_config(self)
        option = self.options[0]
        self.VALIDATOR.validate_inputs(option, prediction, target)
        dtype = torch.promote_types(prediction.dtype, torch.float32)
        if target.is_floating_point():
            dtype = torch.promote_types(dtype, target.dtype)
            target = target.to(dtype)
        prediction = prediction.to(dtype)

        result = None
        for term in self.terms or (self,):
            if term.weight == 0:
                continue
            assert term.option is not None
            function = cast(
                Callable[[Tensor, Tensor, LossConfig], Tensor], term.option.value
            )
            value = function(prediction, target, term)
            if term.weight is not None:
                value = value * term.weight
            result = value if result is None else result + value
        assert result is not None
        self.VALIDATOR.validate_result(option, result)
        return result
