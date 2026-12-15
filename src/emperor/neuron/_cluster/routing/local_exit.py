from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from emperor.halting import StoppingSession
    from emperor.neuron._cluster.routing.local_round import LocalBranch, LocalRound
    from emperor.neuron._exit import WeightedReadinessVoteConfig
    from emperor.neuron._learning import LocalLearningPass


@dataclass(frozen=True)
class ExitDecision:
    receiver: Tensor
    ready: Tensor


class LocalExit(ABC):
    @abstractmethod
    def decide(
        self, current: LocalRound, learning: LocalLearningPass
    ) -> ExitDecision: ...

    @staticmethod
    def best_receiver(
        probabilities: Tensor, coordinates: Tensor, valid: Tensor
    ) -> Tensor:
        maximum = probabilities.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
        candidates = valid & (probabilities == maximum)
        for axis in coordinates.unbind(-1):
            smallest = axis.masked_fill(~candidates, torch.iinfo(axis.dtype).max).amin(
                1, keepdim=True
            )
            candidates = candidates & (axis == smallest)
        return candidates.long().argmax(1)


class PredictionExit(LocalExit):
    def __init__(self, session: StoppingSession, tensor: bool, limit: int) -> None:
        self.session = session
        self.limit = limit
        self.tensor = tensor

    @torch.no_grad()
    def decide(self, current: LocalRound, learning: LocalLearningPass) -> ExitDecision:
        selected = self.best_receiver(
            current.probabilities, current.coordinates, current.valid
        )
        if current.number == self.limit and not self.session.needs_final:
            return ExitDecision(selected, torch.zeros_like(selected, dtype=torch.bool))
        hidden = torch.zeros_like(current.mixture.hidden)
        for branch in current.branches:
            keep = selected[branch.rows] == branch.slots
            hidden[branch.rows[keep]] = branch.tokens.hidden[keep]
        ready = self.session.update(
            hidden.squeeze(1) if self.tensor else hidden,
            current.valid.any(1),
            None if self.tensor else current.mixture.padding,
        )
        return ExitDecision(selected, ready)


class FixedRoundsExit(LocalExit):
    def __init__(self, rounds: int) -> None:
        self.rounds = rounds

    def decide(self, current: LocalRound, learning: LocalLearningPass) -> ExitDecision:
        selected = self.best_receiver(
            current.probabilities, current.coordinates, current.valid
        )
        ready = current.valid.any(dim=1) & (current.number >= self.rounds)
        return ExitDecision(selected, ready)


class WeightedReadinessVote(LocalExit):
    def __init__(self, cfg: WeightedReadinessVoteConfig) -> None:
        self.cfg = cfg

    def decide(self, current: LocalRound, learning: LocalLearningPass) -> ExitDecision:
        logits = torch.full_like(current.probabilities, -torch.inf)
        shared = current.mixture.summary() if self.cfg.shared_summary_flag else None
        for branch in current.branches:
            scores = self.__score(branch, shared, learning)
            logits[branch.rows, branch.slots] = scores
        highest = logits.amax(1, keepdim=True)
        selected = self.best_receiver(
            current.probabilities,
            current.coordinates,
            current.valid & (logits == highest),
        )
        weights = current.probabilities.masked_fill(~current.valid, 0)
        total = weights.sum(dim=1)
        votes = (weights * logits.sigmoid()).sum(dim=1)
        ready = (
            (current.number >= self.cfg.min_rounds)
            & (total > 0)
            & (votes >= total * self.cfg.threshold)
        )
        return ExitDecision(selected, ready)

    def __score(
        self,
        branch: LocalBranch,
        shared: Tensor | None,
        learning: LocalLearningPass,
    ) -> Tensor:
        assert branch.readiness is not None
        summary = branch.tokens.summary() if shared is None else shared[branch.rows]
        logits = branch.readiness.forward_hidden(summary.detach()).squeeze(-1)
        if branch.relative_error is not None:
            target = (branch.relative_error < self.cfg.target_threshold).to(logits)
            loss = F.binary_cross_entropy_with_logits(logits, target, reduction="sum")
            learning.add_readiness(self.cfg.loss_weight * loss, logits.numel())
        return logits.detach()
