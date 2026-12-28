from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, cast

import torch

from emperor.layers._composition.recurrent.validation.fixed_point import (
    FixedPointValidator,
)
from emperor.layers._composition.recurrent.variants.fixed_point.state import (
    EquilibriumStatus,
)
from emperor.nn import Module

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.variants.fixed_point.config import (
        DampedFixedPointSolverConfig,
    )


class DampedFixedPointSolver(Module):
    VALIDATOR = FixedPointValidator

    def __init__(
        self,
        cfg: DampedFixedPointSolverConfig,
        overrides: DampedFixedPointSolverConfig | None = None,
    ) -> None:
        super().__init__()
        policy = deepcopy(cfg)
        if overrides is not None:
            policy.update(overrides)
        self.VALIDATOR.validate_solver(policy)
        policy = policy.with_recurrent_defaults()
        self.tolerance = cast(float, policy.tolerance)
        self.epsilon = cast(float, policy.epsilon)
        self.initial_damping = cast(float, policy.damping)
        self.minimum_damping = cast(float, policy.minimum_damping)
        self.patience = cast(int, policy.patience)
        self.training_decay = cast(float, policy.training_decay)
        self.evaluation_decay = cast(float, policy.evaluation_decay)
        self.tokenwise = cast(bool, policy.tokenwise_residual_flag)

    def initialize(self, hidden: Tensor) -> EquilibriumStatus:
        shape = (hidden.size(0),)
        precision = torch.promote_types(hidden.dtype, torch.float32)
        residual = hidden.new_full(shape, torch.inf, dtype=precision)
        counters = hidden.new_zeros(shape, dtype=torch.long)
        return EquilibriumStatus(
            residual=residual,
            best=residual,
            iterations=counters,
            failures=counters,
            converged=counters.bool(),
            exhausted=counters.bool(),
            damping=residual.new_full(shape, self.initial_damping),
        )

    def _residual(
        self, previous: Tensor, proposal: Tensor, padding: Tensor | None
    ) -> Tensor:
        precision = torch.promote_types(previous.dtype, torch.float32)
        new = proposal.detach().to(precision)
        difference = (new - previous.detach().to(precision)).abs().amax(-1)
        magnitude = new.abs().amax(-1)
        if padding is not None:
            difference = difference.masked_fill(padding, 0)
            magnitude = magnitude.masked_fill(padding, 0)
        difference = difference.reshape(previous.size(0), -1)
        magnitude = magnitude.reshape(previous.size(0), -1)
        if self.tokenwise:
            return (difference / (magnitude + self.epsilon)).amax(-1)
        return difference.amax(-1) / (magnitude.amax(-1) + self.epsilon)

    def _advance(
        self, status: EquilibriumStatus, residual: Tensor, eligible: bool
    ) -> EquilibriumStatus:
        self.VALIDATOR.validate_residual(residual)
        active = ~status.finished
        residual = torch.where(active, residual, status.residual)
        improved = residual < status.best
        failures = torch.where(improved, 0, status.failures + active)
        converged = status.converged | (active & (residual < self.tolerance) & eligible)
        decay = active & (failures >= self.patience) & (residual >= self.tolerance)
        factor = self.training_decay if self.training else self.evaluation_decay
        damping = torch.where(decay, status.damping * factor, status.damping)
        exhausted = status.exhausted | (
            active & ~converged & (damping <= self.minimum_damping) & eligible
        )
        return EquilibriumStatus(
            residual=residual,
            best=torch.minimum(status.best, residual),
            iterations=status.iterations + active,
            failures=torch.where(decay, 0, failures),
            converged=converged,
            exhausted=exhausted,
            damping=damping,
        )

    def forward(
        self,
        previous: Tensor,
        proposal: Tensor,
        status: EquilibriumStatus,
        padding: Tensor | None,
        eligible: bool,
    ) -> tuple[Tensor, EquilibriumStatus]:
        self.VALIDATOR.validate_proposal(previous, proposal)
        residual = self._residual(previous, proposal, padding)
        next_status = self._advance(status, residual, eligible)
        weight = status.damping.masked_fill(status.finished, 0)
        weight = weight.view(-1, *([1] * (previous.ndim - 1)))
        if padding is not None:
            weight = weight.masked_fill(padding.unsqueeze(-1), 0)
        updated = torch.lerp(
            previous, proposal.to(previous.dtype), weight.to(previous.dtype)
        )
        return updated, next_status
