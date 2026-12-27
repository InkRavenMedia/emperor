from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from emperor.halting import HaltingConfig
from emperor.layers import LayerStack, LayerStackConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron._validation.exit import ExitPolicyValidator

if TYPE_CHECKING:
    from emperor.linears import LinearAbstract
    from emperor.neuron._cluster.routing.local_exit import LocalExit


class ExitConfig(ABC):
    VALIDATOR = ExitPolicyValidator

    @abstractmethod
    def validate(self, max_steps: int, *, width: int | None = None) -> None: ...

    @abstractmethod
    def build_policy(self) -> LocalExit: ...

    def build_readiness(self, width: int) -> LinearAbstract | LayerStack | None:
        return None


@dataclass(frozen=True)
class FixedRoundsExitConfig(ExitConfig):
    rounds: int = 2

    def validate(self, max_steps: int, *, width: int | None = None) -> None:
        self.VALIDATOR.validate_rounds("rounds", self.rounds, max_steps)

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
        self.VALIDATOR.validate_readiness_vote(self, max_steps, width)

    def build_readiness(self, width: int) -> LinearAbstract | LayerStack:
        if self.model_config is None:
            head = LinearLayerConfig(input_dim=width, output_dim=1, bias_flag=True)
            return cast("LinearAbstract", head.build())
        stack = HaltingConfig.scalar_gate_stack(self.model_config, width).build()
        self.VALIDATOR.validate_readiness_stack(stack)
        return cast(LayerStack, stack)

    def build_policy(self) -> LocalExit:
        from emperor.neuron._cluster.routing.local_exit import WeightedReadinessVote

        return WeightedReadinessVote(self)
