from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from emperor.halting import HaltingConfig
from emperor.layers import LayerStack, LayerStackConfig
from emperor.linears import LinearLayerConfig

if TYPE_CHECKING:
    from emperor.linears import LinearAbstract
    from emperor.neuron._cluster.routing.local_exit import LocalExit


class ExitConfig(ABC):
    @abstractmethod
    def validate(self, max_steps: int, *, width: int | None = None) -> None: ...

    @abstractmethod
    def build_policy(self) -> LocalExit: ...

    def build_readiness(self, width: int) -> LinearAbstract | LayerStack | None:
        return None

    @staticmethod
    def _validate_rounds(name: str, rounds: int, max_steps: int) -> None:
        if type(rounds) is not int or not 1 <= rounds <= max_steps + 1:
            raise ValueError(f"{name} must be an integer from 1 through max_steps + 1.")


@dataclass(frozen=True)
class FixedRoundsExitConfig(ExitConfig):
    rounds: int = 2

    def validate(self, max_steps: int, *, width: int | None = None) -> None:
        self._validate_rounds("rounds", self.rounds, max_steps)

    def build_policy(self) -> LocalExit:
        from emperor.neuron._cluster.routing.local_exit import FixedRoundsExit

        return FixedRoundsExit(self.rounds)


@dataclass(frozen=True)
class WeightedReadinessVoteConfig(ExitConfig):
    min_rounds: int = 1
    threshold: float = 0.75
    target_threshold: float = 0.25
    loss_weight: float = 0.1
    shared_summary_flag: bool = False
    model_config: LayerStackConfig | None = field(default=None, repr=False)

    def validate(self, max_steps: int, *, width: int | None = None) -> None:
        self._validate_rounds("min_rounds", self.min_rounds, max_steps)
        self.__validate_positive("threshold", self.threshold)
        if self.threshold > 1:
            raise ValueError("threshold must not exceed 1.")
        self.__validate_positive("target_threshold", self.target_threshold)
        self.__validate_positive("loss_weight", self.loss_weight)
        if type(self.shared_summary_flag) is not bool:
            raise TypeError("shared_summary_flag must be a bool.")
        if self.model_config is not None:
            HaltingConfig.scalar_gate_stack(self.model_config, width)

    @staticmethod
    def __validate_positive(name: str, value: float) -> None:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number.")

    def build_readiness(self, width: int) -> LinearAbstract | LayerStack:
        if self.model_config is None:
            head = LinearLayerConfig(input_dim=width, output_dim=1, bias_flag=True)
            return cast("LinearAbstract", head.build())
        stack = HaltingConfig.scalar_gate_stack(self.model_config, width).build()
        if not isinstance(stack, LayerStack):
            raise TypeError("A readiness model must build a LayerStack.")
        return stack

    def build_policy(self) -> LocalExit:
        from emperor.neuron._cluster.routing.local_exit import WeightedReadinessVote

        return WeightedReadinessVote(self)
