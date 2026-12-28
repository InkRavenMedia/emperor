"""Learn difficulty from detached task errors without changing the input mask."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor, nn

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._losses import SupervisionLossOptions
from emperor.supervision._pairs import PositionPairs
from emperor.supervision._validation.objectives import TokenObjectiveValidator

if TYPE_CHECKING:
    from emperor.supervision._config import DifficultyPredictionSupervisionConfig


class DifficultyPredictionSupervision(Supervision):
    VALIDATOR = TokenObjectiveValidator

    def __init__(self, cfg: DifficultyPredictionSupervisionConfig) -> None:
        super().__init__(cfg)
        self.VALIDATOR.validate_prediction_width(cfg.input_dim)
        assert cfg.input_dim is not None and cfg.max_pairs is not None
        self.max_pairs = cfg.max_pairs
        self.margin = self.criterion.options[0] is SupervisionLossOptions.MARGIN_RANKING
        self.rank = (
            self.margin
            or self.criterion.options[0] is SupervisionLossOptions.BINARY_CROSS_ENTROPY
        )
        # A shared bias cancels from every score difference.
        self.predictor = nn.Linear(cfg.input_dim, 1, bias=not self.rank)

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_difficulty(comparison, self.predictor.in_features)
        assert comparison.errors is not None
        errors = comparison.errors.detach()
        eligible = comparison.valid & (comparison.weights > 0)
        targets = errors[eligible]
        self.VALIDATOR.validate_selected_errors(targets)
        predictions = self.predictor(comparison.student[eligible])
        if self.rank:
            return self.__ranking(predictions, errors, eligible, comparison.weights)
        values = self.criterion(predictions, targets.unsqueeze(-1))
        aligned = values.new_zeros(eligible.shape).masked_scatter(eligible, values)
        return Scores.weighted(aligned, comparison.weights * eligible)

    def __ranking(
        self, predictions: Tensor, errors: Tensor, eligible: Tensor, weights: Tensor
    ) -> Scores:
        sampled = PositionPairs.unordered(eligible, self.max_pairs)
        rows, first, second = sampled.rows, sampled.first, sampled.second
        selected = errors[rows, first] != errors[rows, second]
        pairs = PositionPairs(rows[selected], first[selected], second[selected])
        rows, first, second = pairs.rows, pairs.first, pairs.second
        scores = (
            predictions.new_zeros(eligible.shape)
            .masked_scatter(eligible, predictions)
            .float()
        )
        differences = scores[rows, first] - scores[rows, second]
        labels = (errors[rows, first] > errors[rows, second]).float()
        if self.margin:
            labels = 2 * labels - 1
        values = self.criterion(differences.unsqueeze(-1), labels.unsqueeze(-1))
        confidence = weights[rows, first] * weights[rows, second]
        return pairs.weighted(values, confidence, weights.size(0))
