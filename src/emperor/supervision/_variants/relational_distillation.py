"""Compare scalar distances, similarities or angles with a shared sample of indices."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._losses import CosineMetric, SupervisionLossOptions
from emperor.supervision._options import RelationOptions
from emperor.supervision._pairs import PositionPairs
from emperor.supervision._validation.objectives import TokenObjectiveValidator

if TYPE_CHECKING:
    from emperor.supervision._config import RelationalDistillationSupervisionConfig


class RelationalDistillationSupervision(Supervision):
    clean_reference = True
    VALIDATOR = TokenObjectiveValidator

    def __init__(self, cfg: RelationalDistillationSupervisionConfig) -> None:
        super().__init__(cfg)
        assert cfg.max_pairs is not None
        self.max_pairs = cfg.max_pairs
        self.relation = cfg.relation

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_vectors(comparison)
        assert comparison.target is not None
        anchors = comparison.valid & (comparison.weights > 0)
        if self.relation is RelationOptions.DISTANCE:
            # A single distinct distance divided by its own mean is constant.
            anchors = anchors & (comparison.valid.sum(dim=1, keepdim=True) >= 3)
        if self.relation is RelationOptions.ANGLE:
            pairs = PositionPairs.angles(anchors, comparison.valid, self.max_pairs)
        else:
            pairs = PositionPairs.unordered(
                comparison.valid, self.max_pairs, anchors=anchors
            )
        prediction = self.__relations(comparison.student, pairs)
        target = self.__relations(comparison.target, pairs)
        values = self.criterion(prediction.unsqueeze(-1), target.unsqueeze(-1))
        weights = pairs.support(comparison.weights)
        return pairs.weighted(values, weights, comparison.student.size(0))

    def __relations(self, features: Tensor, pairs: PositionPairs) -> Tensor:
        if self.relation is RelationOptions.COSINE:
            return pairs.cosine(features)
        first = features[pairs.rows, pairs.first].float()
        second = features[pairs.rows, pairs.second].float()
        if self.relation is RelationOptions.ANGLE:
            assert pairs.third is not None
            third = features[pairs.rows, pairs.third].float()
            return CosineMetric.similarity(second - first, third - first)
        distances = SupervisionLossOptions.EUCLIDEAN(first, second)
        counts = (distances > 0).to(distances.dtype)
        zeros = distances.new_zeros(features.size(0))
        total = zeros.scatter_add(0, pairs.rows, distances)
        positive = zeros.scatter_add(0, pairs.rows, counts)
        mean = total / positive.clamp_min(1)
        return distances / mean[pairs.rows].clamp_min(1e-4)
