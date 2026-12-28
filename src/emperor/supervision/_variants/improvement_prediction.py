"""Predict the signed decrease in detached classification error at a later event."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._losses import SupervisionLossOptions
from emperor.supervision._validation.objectives import ReadoutValidator

if TYPE_CHECKING:
    from emperor.supervision._config import ImprovementPredictionSupervisionConfig


class ImprovementPredictionSupervision(Supervision):
    VALIDATOR = ReadoutValidator

    def __init__(self, cfg: ImprovementPredictionSupervisionConfig) -> None:
        super().__init__(cfg)
        self.VALIDATOR.validate_prediction_width(cfg.input_dim)
        assert cfg.input_dim is not None
        self.predictor = nn.Linear(cfg.input_dim, 1)

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_readout(
            comparison, labels_required=True, reference_required=True
        )
        self.VALIDATOR.validate_class_token(comparison, self.predictor.in_features)
        current, future, labels = (
            comparison.logits,
            comparison.target_logits,
            comparison.labels,
        )
        assert current is not None and future is not None and labels is not None
        eligible = labels >= 0
        selected = labels[eligible]
        earlier_error = SupervisionLossOptions.CROSS_ENTROPY(
            current.detach()[eligible], selected
        )
        later_error = earlier_error.new_zeros(earlier_error.shape)
        destinations = comparison.future_logits or (
            (future, labels.new_ones(labels.shape)),
        )
        for scores, weight in destinations:
            later_error = later_error + weight[
                eligible
            ] * SupervisionLossOptions.CROSS_ENTROPY(
                scores.detach()[eligible], selected
            )
        prediction = self.predictor(comparison.student[eligible, 0])
        values = self.criterion(prediction, (earlier_error - later_error).unsqueeze(-1))
        return Scores.selected(values, eligible)
