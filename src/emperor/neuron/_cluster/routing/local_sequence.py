from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from emperor.layers import LayerState
from emperor.neuron._learning import LocalLearningPass
from emperor.neuron._trace import NeuronClusterTraceStep

from .local_producers import LocalProducers
from .local_round import LocalRound
from .sequence_tokens import SequenceTokens

if TYPE_CHECKING:
    from .local_exit import LocalExit
    from .sequence_visits import SequenceVisits


class LocalSequence:
    def __init__(self, visits: SequenceVisits, policy: LocalExit) -> None:
        self.visits = visits
        self.policy = policy
        self.producers: LocalProducers | None = None

    def route(
        self,
        tokens: SequenceTokens,
        initial_loss: torch.Tensor | None,
        return_trace: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, list[NeuronClusterTraceStep]]:
        rows = torch.arange(tokens.hidden.size(0), device=tokens.hidden.device)
        self.producers = LocalProducers(rows)
        if not rows.numel():
            loss = LayerState.sum_losses(tokens.hidden.sum(), initial_loss)
            steps = [self.__empty_entry(tokens.hidden)] if return_trace else []
            return tokens.hidden, loss, steps
        if (
            self.visits.owner.sequence_routing_mode is not None
            and tokens.padding.all(dim=1).any()
        ):
            raise ValueError("Local routing requires a valid token for each sample.")
        probabilities, coordinates, _ = self.visits.routing.route_entry_input(
            tokens.summary().detach()
        )
        history: list[SequenceTokens] = []
        if self.visits.history_enabled:
            history.append(replace(tokens, hidden=tokens.hidden.detach()))

        active = torch.ones_like(rows, dtype=torch.bool)
        halted = torch.zeros_like(active)
        learning = LocalLearningPass()
        loss = LayerState.sum_losses(tokens.hidden.new_zeros(()), initial_loss)
        steps: list[NeuronClusterTraceStep] = []
        limit = self.visits.owner.max_steps + 1
        for number in range(1, limit + 1):
            current = LocalRound.process(
                self.visits,
                learning,
                number,
                tokens,
                active,
                probabilities,
                coordinates,
                history,
            )
            loss = LayerState.sum_losses(loss, current.loss)
            decision = self.policy.decide(current, learning)
            self.producers.record(current, decision.receiver, rows)
            winner = current.probabilities.argmax(1)
            escaped = active & ~current.valid[rows, winner]
            halted = halted | (active & decision.ready & ~escaped)
            active = active & ~escaped & ~halted & (number < limit)
            if return_trace:
                steps.append(current.trace(winner, decision.receiver, halted, active))
            if not active.any():
                break
            tokens = current.mixture
            if self.visits.history_enabled:
                history.append(tokens)
            routes = self.visits.depart(
                tokens, coordinates[rows, winner], active, escaped, loss.new_zeros(())
            )
            if routes.probabilities is None or routes.coordinates is None:
                break
            probabilities, coordinates = routes.probabilities, routes.coordinates
            active = routes.called_mask

        hidden = self.producers.gather()
        loss = LayerState.sum_losses(loss, learning.finish())
        return hidden, loss, steps

    def __empty_entry(self, hidden: torch.Tensor) -> NeuronClusterTraceStep:
        width = self.visits.owner.entry_sampler_config.top_k
        assert width is not None
        branches = hidden.new_empty((0, width), dtype=torch.bool)
        rows = hidden.new_empty((0,), dtype=torch.bool)
        return NeuronClusterTraceStep.capture(
            hidden.new_empty((0, width)),
            hidden.new_empty((0, width, 3), dtype=torch.long),
            branches,
            branches,
            rows.long(),
            rows,
            rows,
        )
