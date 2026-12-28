from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.supervision._predictor import RepresentationSupervision

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._context import SupervisionContext
    from emperor.supervision._views import Views


class CompressionDistillationSupervision(RepresentationSupervision):
    """Isolate compression using the same masked input and matching stochastic state."""

    def pair(
        self, views: Views, binding: Binding
    ) -> tuple[SupervisionContext, SupervisionContext]:
        student, mask = views.masked(binding)
        restored_reference = views.require(
            binding, views.student, mask=mask, teacher=True, bypass=True
        )
        return student, restored_reference
