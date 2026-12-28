"""Score the selected readout against labels or a paired distribution."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._options import TargetOptions
from emperor.supervision._validation.objectives import ReadoutValidator

if TYPE_CHECKING:
    from emperor.supervision._config import ClassificationConsistencySupervisionConfig


class ClassificationConsistencySupervision(Supervision):
    VALIDATOR = ReadoutValidator

    def __init__(self, cfg: ClassificationConsistencySupervisionConfig) -> None:
        super().__init__(cfg)
        self.labeled = cfg.target is TargetOptions.LABELS
        self.clean_reference = bool(cfg.clean_target_flag)

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_readout(
            comparison,
            labels_required=self.labeled,
            reference_required=not self.labeled,
        )
        logits = comparison.logits
        labels = comparison.labels
        target = labels if self.labeled else comparison.target_logits
        assert logits is not None and target is not None
        if comparison.future_logits:
            eligible = (
                torch.ones(logits.size(0), dtype=torch.bool, device=logits.device)
                if labels is None
                else labels >= 0
            )
            return Scores.selected(
                self.__future(logits, comparison.future_logits, eligible), eligible
            )
        if labels is None:
            values = self.criterion(logits, target)
            return Scores(values, values.new_ones(values.shape).bool())
        eligible = labels >= 0
        values = self.criterion(logits[eligible], target[eligible])
        return Scores.selected(values, eligible)

    def __future(
        self,
        logits: Tensor,
        targets: tuple[tuple[Tensor, Tensor], ...],
        eligible: Tensor,
    ) -> Tensor:
        # Average probabilities at each criterion's temperature. Averaging
        # logits instead would give a normalized geometric mean.
        values = logits[eligible].float().new_zeros((logits[eligible].size(0),))
        for term in self.criterion.terms or (self.criterion,):
            if term.weight == 0:
                continue
            temperature = term.temperature or 1.0
            parts = [
                (scores[eligible].float() / temperature).log_softmax(-1)
                + weight[eligible, None].log()
                for scores, weight in targets
            ]
            reference = torch.stack(parts).logsumexp(0) * temperature
            values = values + (term.weight or 1.0) * replace(term, weight=None)(
                logits[eligible], reference
            )
        return values
