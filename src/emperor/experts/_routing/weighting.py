from typing import cast

from torch import Tensor

from emperor.experts._config import TokenMixtureOfExpertsConfig
from emperor.experts._options import ExpertWeightingPositionOptions
from emperor.experts._validation.experts import ExpertsValidator


class ExpertWeightingHandler:
    VALIDATOR = ExpertsValidator

    def __init__(self, cfg: TokenMixtureOfExpertsConfig) -> None:
        position = (
            cfg.weighting_position_option if cfg.weighted_parameters_flag else None
        )
        self.before = position == ExpertWeightingPositionOptions.BEFORE_EXPERTS
        self.after = position == ExpertWeightingPositionOptions.AFTER_EXPERTS

    def apply_before(
        self, expert_samples: Tensor, probabilities: Tensor | None
    ) -> Tensor:
        if not self.before:
            return expert_samples
        return self.__weight_rows(expert_samples, probabilities)

    def apply_after(
        self, expert_outputs: Tensor, probabilities: Tensor | None
    ) -> Tensor:
        if not self.after:
            return expert_outputs
        return self.__weight_rows(expert_outputs, probabilities)

    @classmethod
    def __weight_rows(cls, rows: Tensor, probabilities: Tensor | None) -> Tensor:
        cls.VALIDATOR.validate_routing_probabilities(probabilities)
        return rows * cast(Tensor, probabilities).reshape(-1, 1)
