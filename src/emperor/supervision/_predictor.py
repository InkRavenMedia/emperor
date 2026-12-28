"""Prediction heads are registered once when the owning configuration is built."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn
from torch.nn import functional as F

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._options import PredictorOptions

if TYPE_CHECKING:
    from emperor.supervision._config import SupervisionConfig


class RepresentationSupervision(Supervision):
    def __init__(self, cfg: SupervisionConfig) -> None:
        super().__init__(cfg)
        settings = cfg.predictor_config
        assert settings is not None
        self.residual = settings.option is PredictorOptions.RESIDUAL
        self.predictor: nn.Module
        if settings.option is PredictorOptions.DIRECT:
            self.predictor = nn.Identity()
            return
        self.VALIDATOR.validate_prediction_width(cfg.input_dim)
        width = cfg.input_dim
        assert width is not None
        if settings.option is PredictorOptions.MLP or settings.hidden_dim is not None:
            hidden = settings.hidden_dim or width
            self.predictor = nn.Sequential(
                nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
            )
        else:
            self.predictor = nn.Linear(width, width)

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_vectors(comparison)
        self.VALIDATOR.validate_representation(
            comparison.student.size(-1), self.cfg.input_dim, self.cfg.normalize_flag
        )
        target = comparison.target
        assert target is not None
        weights = comparison.weights * comparison.valid
        active = weights > 0
        student = comparison.student[active]
        target = target[active]
        prediction = self.predictor(student)
        if self.residual:
            prediction = student + prediction
        if self.cfg.normalize_flag:
            prediction = F.layer_norm(prediction.float(), prediction.shape[-1:])
            target = F.layer_norm(target.float(), target.shape[-1:])
        distance = self.criterion(prediction, target)
        values = distance.new_zeros(active.shape).masked_scatter(active, distance)
        return Scores.weighted(values, weights)
