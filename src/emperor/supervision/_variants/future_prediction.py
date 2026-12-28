from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.supervision._predictor import RepresentationSupervision

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.supervision._alignment import AlignedEvent
    from emperor.supervision._config import FuturePredictionSupervisionConfig


class FuturePredictionSupervision(RepresentationSupervision):
    """Predict later representations with a target normalized per available position."""

    def __init__(self, cfg: FuturePredictionSupervisionConfig) -> None:
        super().__init__(cfg)
        self.clean_reference = bool(cfg.clean_target_flag)

    def target_features(self, group: AlignedEvent, *, joint: bool) -> Tensor:
        if len(group.destinations) == 1:
            return super().target_features(group, joint=joint)
        right = None
        for destination in group.destinations:
            target = destination.event.hidden
            value = (target if joint else target.detach())[destination.positions]
            weight = destination.weight.unsqueeze(-1)
            part = value.masked_fill(weight == 0, 0) * weight
            right = part if right is None else right + part
        assert right is not None
        return right
