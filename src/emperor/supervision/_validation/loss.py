"""Stateless validation for supervision loss mixtures and their tensor domains."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

if TYPE_CHECKING:
    from emperor.supervision._losses import LossConfig, SupervisionLossOptions


class LossValidator:
    @classmethod
    def validate_config(
        cls, cfg: LossConfig, *, location: str = "supervision.loss"
    ) -> None:
        from emperor.supervision._losses import LossConfig

        if cfg.weight is not None:
            raise ValueError(f"{location}.weight belongs only to a mixture term.")
        if cfg.terms is None:
            cls.validate_term(cfg, location)
            return
        if not isinstance(cast(object, cfg.terms), (tuple, list)) or not cfg.terms:
            raise ValueError(
                f"{location}.terms must be a nonempty list or tuple of LossConfig."
            )
        if cfg.option is not None:
            raise ValueError(f"{location}.terms cannot be combined with option.")
        cls.validate_settings(cfg, location)
        for index, term in enumerate(cfg.terms):
            term_location = f"{location}.terms[{index}]"
            if not isinstance(cast(object, term), LossConfig):
                raise TypeError(f"{term_location} must be a LossConfig.")
            if term.terms is not None:
                raise ValueError(f"{term_location} cannot contain nested terms.")
            term.VALIDATOR.validate_term(term, term_location)
        if not cfg.options:
            raise ValueError(f"{location}.terms require at least one positive weight.")
        if len({cls._domain(option) for option in cfg.options}) > 1:
            raise ValueError(f"{location}.terms must have compatible target domains.")

    @classmethod
    def validate_term(cls, cfg: LossConfig, location: str) -> None:
        from emperor.supervision._losses import SupervisionLossOptions

        if not isinstance(cfg.option, SupervisionLossOptions):
            raise TypeError(
                f"{location}.option must be a SupervisionLossOptions member."
            )
        cls.validate_settings(cfg, location)

    @staticmethod
    def validate_settings(cfg: LossConfig, location: str) -> None:
        from emperor.supervision._losses import SupervisionLossOptions as Loss

        for name, value, options, allow_zero in (
            ("weight", cfg.weight, (), True),
            (
                "temperature",
                cfg.temperature,
                (Loss.KL_DIVERGENCE, Loss.JS_DIVERGENCE),
                False,
            ),
            ("beta", cfg.beta, (Loss.SMOOTH_L1,), True),
            ("delta", cfg.delta, (Loss.HUBER,), False),
            ("margin", cfg.margin, (Loss.MARGIN_RANKING,), True),
        ):
            if value is None:
                continue
            if options and cfg.option not in options:
                names = " or ".join(option.name for option in options)
                raise ValueError(f"{location}.{name} requires {names}.")
            if type(value) not in (int, float):
                raise TypeError(f"{location}.{name} must be a real number.")
            if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
                domain = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{location}.{name} must be finite and {domain}.")

    @staticmethod
    def _domain(option: SupervisionLossOptions) -> str:
        if option in (option.KL_DIVERGENCE, option.JS_DIVERGENCE):
            return "logits"
        if option in (
            option.CROSS_ENTROPY,
            option.BINARY_CROSS_ENTROPY,
            option.MARGIN_RANKING,
        ):
            return option.name
        return "vector"

    @classmethod
    def validate_inputs(
        cls, option: SupervisionLossOptions, prediction: Tensor, target: Tensor
    ) -> None:
        name = option.name
        if not isinstance(cast(object, prediction), Tensor) or not isinstance(
            cast(object, target), Tensor
        ):
            raise TypeError(f"{name} requires prediction and target tensors.")
        if prediction.device != target.device:
            raise ValueError(f"{name} needs prediction and target on the same device.")
        if not prediction.is_floating_point():
            raise TypeError(f"{name} requires floating point predictions.")
        if prediction.ndim == 0 or prediction.shape[-1] == 0:
            raise ValueError(f"{name} requires a nonempty feature axis.")
        if cls._domain(option) == "logits" or option is option.CROSS_ENTROPY:
            if prediction.shape[-1] < 2:
                raise ValueError(f"{name} requires at least two classes.")
        expected = (
            prediction.shape[:-1]
            if option is option.CROSS_ENTROPY
            else prediction.shape
        )
        if target.shape != expected:
            raise ValueError(
                f"{name} expected target shape {tuple(expected)}, got {tuple(target.shape)}."
            )
        if option is option.CROSS_ENTROPY:
            if target.dtype not in (torch.int32, torch.int64):
                raise TypeError(f"{name} requires integer class labels.")
            if ((target < 0) | (target >= prediction.shape[-1])).any():
                raise ValueError(f"{name} targets must be valid class indices.")
            return
        if not target.is_floating_point():
            raise TypeError(f"{name} requires floating point targets.")
        if option is option.BINARY_CROSS_ENTROPY:
            if not ((target >= 0) & (target <= 1)).all():
                raise ValueError(f"{name} targets must be probabilities in [0, 1].")
        if option is option.MARGIN_RANKING:
            if prediction.shape[-1] != 1:
                raise ValueError(f"{name} expects a singleton score-difference axis.")
            if not (target.abs() == 1).all():
                raise ValueError(f"{name} requires signed targets +1 or -1. Skip ties.")

    @staticmethod
    def validate_result(option: SupervisionLossOptions, result: Tensor) -> None:
        if not result.isfinite().all():
            raise ValueError(
                f"{option.name} requires finite scores. Check eligible inputs and loss settings."
            )
