from __future__ import annotations

import math

import torch
from torch import Tensor

from emperor.compression._methods import OptimalTransportConfig
from emperor.compression._variants.assignment_validation import TransportValidator
from emperor.compression._variants.assignments import AssignmentCompression


class OptimalTransportCompression(AssignmentCompression):
    """Balance each valid input against its active slots using log-domain Sinkhorn."""

    METHOD_CONFIG = OptimalTransportConfig
    VALIDATOR = TransportValidator

    def _log_plan(self, scores: Tensor) -> Tensor:
        settings = self.cfg.method_or_default(OptimalTransportConfig)
        iterations = settings.iterations or 32
        tolerance = settings.tolerance or 0.0
        tokens, slots = scores.shape[1:]
        log_row = -math.log(tokens)
        log_column = -math.log(slots)
        plan = scores
        converged = None
        for _ in range(iterations):
            # Subtracting a rounded logsumexp loses tie mass at large offsets.
            rows = plan.log_softmax(dim=2) + log_row
            updated = rows.log_softmax(dim=1) + log_column
            plan = (
                updated
                if converged is None
                else torch.where(converged[:, None, None], plan, updated)
            )
            if tolerance:
                mass = plan.detach().exp()
                row_error = (mass.sum(dim=2) - 1 / tokens).abs().amax(dim=1)
                column_error = (mass.sum(dim=1) - 1 / slots).abs().amax(dim=1)
                converged = row_error.maximum(column_error) <= tolerance
                if converged.all():
                    break
        return plan
