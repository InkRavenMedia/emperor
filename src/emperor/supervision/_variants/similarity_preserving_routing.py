"""Match input-pair cosines in the live score space before hard routing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._pairs import PositionPairs
from emperor.supervision._validation.objectives import TokenObjectiveValidator

if TYPE_CHECKING:
    from emperor.supervision._config import SimilarityPreservingRoutingSupervisionConfig


class SimilarityPreservingRoutingSupervision(Supervision):
    """Sampled similarity matching for routers with a common destination order."""

    VALIDATOR = TokenObjectiveValidator

    def __init__(self, cfg: SimilarityPreservingRoutingSupervisionConfig) -> None:
        super().__init__(cfg)
        assert cfg.max_pairs is not None
        self.max_pairs = cfg.max_pairs

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_router(comparison)
        assert comparison.target is not None
        pairs = PositionPairs.unordered(
            comparison.valid,
            self.max_pairs,
            anchors=comparison.valid & (comparison.weights > 0),
        )
        preferences = pairs.cosine(comparison.student)
        inputs = pairs.cosine(comparison.target.detach())
        values = self.criterion(preferences.unsqueeze(-1), inputs.unsqueeze(-1))
        return pairs.weighted(
            values, pairs.support(comparison.weights), comparison.student.size(0)
        )
