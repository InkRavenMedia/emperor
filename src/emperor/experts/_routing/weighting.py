"""Apply route probabilities to token features or expert outputs."""

from torch import Tensor

from emperor.experts._config import TokenMixtureOfExpertsConfig
from emperor.experts._options import ExpertWeightingPositionOptions


class ExpertWeightingHandler:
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

    @staticmethod
    def __weight_rows(rows: Tensor, probabilities: Tensor | None) -> Tensor:
        if probabilities is None:
            raise ValueError("Expert weighting requires routing probabilities.")
        return rows * probabilities.reshape(-1, 1)
