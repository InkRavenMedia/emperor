from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypeGuard

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from emperor.neuron._neuron.core import Neuron

    from .config import VisitOptimizerConfig
    from .optimizer import VisitOptimizer


class VisitOptimizerConfigValidator:
    @classmethod
    def validate(cls, config: VisitOptimizerConfig) -> None:
        cls.validate_optimizer_option(config.optimizer_option)
        cls.validate_warmup_steps(config.warmup_steps)
        cls.validate_learning_schedule(config)

    @staticmethod
    def validate_optimizer_option(option: object) -> None:
        from .config import NeuronOptimizerOptions

        if type(option) is not NeuronOptimizerOptions:
            raise TypeError("optimizer_option requires a NeuronOptimizerOptions value.")

    @staticmethod
    def validate_warmup_steps(warmup_steps: int) -> None:
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer.")

    @staticmethod
    def validate_learning_schedule(config: VisitOptimizerConfig) -> None:
        for name, value in (
            ("learning_rate", config.learning_rate),
            ("weight_decay", config.weight_decay),
            ("gradient_clip_val", config.gradient_clip_val),
            ("decay_rate", config.decay_rate),
        ):
            if value is None and name == "gradient_clip_val":
                continue
            if (
                value is None
                or type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite nonnegative number.")
        if not 0 < config.decay_rate <= 1:
            raise ValueError("decay_rate must be in (0, 1].")


class VisitOptimizerValidator:
    @staticmethod
    def validate_private_owner(owner: Neuron, child: Neuron) -> None:
        if owner is not child:
            raise ValueError("A private parameter cannot belong to two Neurons.")

    @staticmethod
    def validate_private_roles(
        module: nn.Module, owners: Mapping[int, Neuron], private_names: set[str]
    ) -> None:
        for name, parameter in module.named_parameters(remove_duplicate=False):
            if id(parameter) in owners and name not in private_names:
                raise ValueError("A private parameter cannot also have an outer role.")

    @staticmethod
    def validate_closed_update(
        failed: bool, load_errors: list[str], batch: object | None
    ) -> None:
        if failed or load_errors:
            raise RuntimeError("Partial Neuron update. Restore a clean checkpoint.")
        if batch is not None:
            raise RuntimeError(
                "Unfinished Neuron update. Complete supervised backward or "
                "restore a clean checkpoint before continuing."
            )

    @staticmethod
    def validate_supervision_owner(neuron: Neuron, optimizer: VisitOptimizer) -> None:
        if neuron.updates is not optimizer:
            raise RuntimeError("Cannot supervise another Neuron's parameters.")

    @staticmethod
    def _is_materialized(value: object) -> TypeGuard[Tensor]:
        return (
            isinstance(value, Tensor)
            and not nn.parameter.is_lazy(value)
            and value.layout is torch.strided
            and not value.is_meta
            and not value.is_nested
        )

    @classmethod
    def validate_checkpoint_counts(cls, counts: object, prefix: str) -> None:
        if (
            not cls._is_materialized(counts)
            or counts.dtype != torch.long
            or counts.shape != (4,)
        ):
            raise RuntimeError(
                f"Missing or invalid Neuron update counters at {prefix}."
            )

    @classmethod
    def validate_checkpoint_tensor(cls, value: object, key: str) -> None:
        if not cls._is_materialized(value):
            raise RuntimeError(f"Invalid Neuron optimizer checkpoint at {key}.")

    @staticmethod
    def validate_retirement_marker(value: Tensor, key: str) -> None:
        if value.dtype != torch.bool or value.ndim or not bool(value):
            raise RuntimeError(f"Invalid Neuron optimizer checkpoint at {key}.")

    @staticmethod
    def validate_checkpoint_totals(
        prefix: str,
        visits: int,
        local: int,
        supervised: int,
        size: int,
        moments: Mapping[str, Mapping[str, Tensor]],
        retired: bool,
        adam: bool,
    ) -> None:
        if (
            min(visits, local, supervised, size) < 0
            or max(local, supervised) > visits
            or len(moments) != size
            or (retired and size != 0)
            or (bool(moments) or retired) != (adam and local + supervised > 0)
        ):
            raise RuntimeError(f"Incompatible Neuron optimizer checkpoint at {prefix}.")

    @classmethod
    def validate_optimizer_state(
        cls,
        owned: Mapping[str, nn.Parameter],
        incoming: Mapping[str, dict[str, Tensor]],
        completed_steps: int,
    ) -> None:
        for name, state in incoming.items():
            if (
                name not in owned
                or state.keys() != {"step", "exp_avg", "exp_avg_sq"}
                or not cls._is_valid_step(state["step"], completed_steps)
                or state["exp_avg"].shape != owned[name].shape
                or state["exp_avg_sq"].shape != owned[name].shape
            ):
                raise RuntimeError(
                    f"Incompatible Neuron optimizer checkpoint for {name}."
                )
            cls.validate_optimizer_moments(name, state["exp_avg"], state["exp_avg_sq"])

    @staticmethod
    def validate_optimizer_moments(name: str, mean: Tensor, variance: Tensor) -> None:
        if (
            mean.dtype
            not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or variance.dtype != mean.dtype
        ):
            raise RuntimeError(f"Incompatible Neuron optimizer checkpoint for {name}.")
        if not mean.numel():
            return
        lowest_mean, highest_mean = mean.aminmax()
        lowest_variance, highest_variance = variance.aminmax()
        if not (
            math.isfinite(lowest_mean.item())
            and math.isfinite(highest_mean.item())
            and lowest_variance.item() >= 0
            and math.isfinite(highest_variance.item())
        ):
            raise RuntimeError(f"Incompatible Neuron optimizer checkpoint for {name}.")

    @staticmethod
    def _is_valid_step(step: Tensor, completed_steps: int) -> bool:
        if step.ndim or step.dtype not in (torch.float32, torch.float64):
            return False
        value = float(step)
        return value.is_integer() and 0 < value <= completed_steps
