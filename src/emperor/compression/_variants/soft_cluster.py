from __future__ import annotations

from torch import Tensor

from emperor.compression._methods import SoftClusterConfig
from emperor.compression._variants.assignments import AssignmentCompression


class SoftClusterCompression(AssignmentCompression):
    """Each token competes across slots before computing slot centroids."""

    METHOD_CONFIG = SoftClusterConfig

    def _log_plan(self, scores: Tensor) -> Tensor:
        return scores.log_softmax(dim=2)
