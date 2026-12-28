"""Use the effect of omitting a message to teach the live routing gates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._validation.objectives import CooperationValidator

if TYPE_CHECKING:
    from emperor.supervision._context import Mixture


class NeuronCooperationSupervision(Supervision):
    clean_reference = True
    VALIDATOR = CooperationValidator

    def contributions(
        self, mixture: Mixture, teacher: Tensor, support: Tensor
    ) -> Scores:
        """Score each message against the same reference and token support."""
        self.VALIDATOR.validate_mixture(mixture, teacher, support)
        hidden = mixture.hidden.detach().float()
        gates = mixture.gates.detach().float()
        target = teacher.detach().float()
        support = support.detach().float()
        full = self.__error(hidden, target, support)
        mass = gates.sum(dim=1)
        covered = support.sum(dim=1) > 0
        utilities = torch.zeros_like(gates)
        available = torch.zeros_like(gates, dtype=torch.bool)

        # Preserve total selected mass, including the relay from escaped
        # routes. Only real messages can receive credit for helping.
        for message in mixture.messages:
            rows, slots = message.rows, message.slots
            weight = gates[rows, slots]
            remaining = mass[rows] - weight
            usable = covered[rows] & (weight > 0) & (remaining > 0)
            scale = mass[rows] / remaining.masked_fill(~usable, 1)
            omitted = (
                hidden[rows] - weight[:, None, None] * message.hidden.detach().float()
            )
            without = self.__error(
                omitted * scale[:, None, None], target[rows], support[rows]
            )
            utilities[rows, slots] = without - full[rows]
            available[rows, slots] = usable
        comparison = Comparison(
            student=mixture.gates,
            target=utilities,
            valid=available,
            weights=available.float(),
        )
        return self(comparison)

    @staticmethod
    def __error(prediction: Tensor, target: Tensor, support: Tensor) -> Tensor:
        residual = (prediction - target).masked_fill((support == 0).unsqueeze(-1), 0)
        squared = residual.square().mean(dim=-1)
        mass = support.sum(dim=-1)
        return (squared * support).sum(dim=-1) / mass.masked_fill(mass == 0, 1)

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_utilities(comparison)
        assert comparison.target is not None
        gates = comparison.student
        if gates.size(-1) < 2:
            return Scores.empty(gates)
        available = comparison.valid & (comparison.weights > 0) & (gates > 0)
        utilities = comparison.target.detach().masked_fill(~available, -torch.inf)
        best, indices = utilities.topk(2, dim=-1)
        tied = torch.isclose(best[:, 0], best[:, 1])
        eligible = (available.sum(dim=-1) >= 2) & (best[:, 0] > 0) & ~tied

        # Softmax of log gate weights renormalizes over available helpers.
        positive = gates[eligible].float().clamp_min(torch.finfo(gates.dtype).tiny)
        logits = positive.log().masked_fill(~available[eligible], -torch.inf)
        values = self.criterion(logits, indices[eligible, 0])
        return Scores.selected(values, eligible)
