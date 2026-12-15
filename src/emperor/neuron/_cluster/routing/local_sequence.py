from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from emperor.layers import LayerState
from emperor.neuron._learning import LocalLearningPass
from emperor.neuron._learning.batch import LocalLearningBatch
from emperor.neuron._options import NeuronFeedbackOptions, NeuronUpdateOptions
from emperor.neuron._trace import NeuronClusterTraceStep

from .local_producers import LocalProducers
from .local_round import LocalRound, SenderGates
from .sequence_tokens import SequenceTokens

if TYPE_CHECKING:
    from .local_exit import ExitDecision, LocalExit
    from .sequence_visits import SequenceVisits


class LocalTraversal:
    def __init__(self, rows: torch.Tensor, limit: int, return_trace: bool) -> None:
        self.rows = rows
        self.limit = limit
        self.return_trace = return_trace
        self.steps: list[NeuronClusterTraceStep] = []
        self.active = torch.ones_like(rows, dtype=torch.bool)
        self.halted = torch.zeros_like(self.active)
        self.producers = LocalProducers(rows)

    def advance(
        self, current: LocalRound, decision: ExitDecision
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.producers.record(current, decision.receiver, self.rows)
        current.branches.clear()
        winner = current.probabilities.argmax(1)
        escaped = self.active & ~current.valid[self.rows, winner]
        self.halted = self.halted | (self.active & decision.ready & ~escaped)
        self.active = (
            self.active & ~escaped & ~self.halted & (current.number < self.limit)
        )
        if self.return_trace:
            self.steps.append(
                current.trace(winner, decision.receiver, self.halted, self.active)
            )
        return winner, escaped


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
        traversal = LocalTraversal(rows, self.visits.owner.max_steps + 1, return_trace)
        self.producers = traversal.producers
        if not rows.numel():
            loss = LayerState.sum_losses(tokens.hidden.sum(), initial_loss)
            steps = [self.__empty_entry(tokens.hidden)] if return_trace else []
            return tokens.hidden, loss, steps
        if (
            self.visits.owner.sequence_routing_mode is not None
            and tokens.padding.all(dim=1).any()
        ):
            raise ValueError("Local routing requires a valid token for each sample.")
        learning = LocalLearningPass()
        loss = LayerState.sum_losses(tokens.hidden.new_zeros(()), initial_loss)
        try:
            loss = self.__traverse(tokens, traversal, learning, loss)
            hidden = self.producers.gather()
            loss = LayerState.sum_losses(loss, learning.finish())
        except BaseException:
            learning.clear()
            self.producers.outputs.clear()
            raise
        return hidden, loss, traversal.steps

    def __traverse(
        self,
        tokens: SequenceTokens,
        traversal: LocalTraversal,
        learning: LocalLearningPass,
        loss: torch.Tensor,
    ) -> torch.Tensor:
        probabilities, coordinates, _ = self.visits.routing.route_entry_input(
            tokens.summary().detach()
        )
        history: list[SequenceTokens] = []
        if self.visits.history_enabled:
            history.append(replace(tokens, hidden=tokens.hidden.detach()))

        gates = self.__sender_gates()
        for number in range(1, traversal.limit + 1):
            current = LocalRound.process(
                self.visits,
                learning,
                number,
                tokens,
                traversal.active,
                probabilities,
                coordinates,
                history,
                gates,
            )
            loss = LayerState.sum_losses(loss, current.loss)
            decision = self.policy.decide(current, learning)
            winner, escaped = traversal.advance(current, decision)
            if not traversal.active.any():
                break
            tokens = current.mixture
            if self.visits.history_enabled:
                history.append(tokens)
            routes = self.visits.depart(
                tokens,
                coordinates[traversal.rows, winner],
                traversal.active,
                escaped,
                loss.new_zeros(()),
                prepare_gates=gates.defer if gates is not None else None,
            )
            if routes.probabilities is None or routes.coordinates is None:
                break
            probabilities, coordinates = routes.probabilities, routes.coordinates
            traversal.active = routes.called_mask
        return loss

    def __sender_gates(self) -> SenderGates | None:
        owner = self.visits.owner
        config = owner.cfg.learning_config
        assert config is not None
        if not owner.training or not torch.is_grad_enabled():
            return None
        feedback = config.feedback
        if config.update_option is NeuronUpdateOptions.PER_VISIT:
            if not LocalLearningBatch.is_active():
                return None
            immediate = (
                feedback.reconstruction is not None
                and feedback.reconstruction.weight > 0
            ) or (
                feedback.synthetic is not None
                and feedback.synthetic.injection_weight > 0
            )
            return SenderGates(revisits_only=not immediate)
        if feedback.feedback_option is NeuronFeedbackOptions.MEMORY:
            return SenderGates(revisits_only=True)
        return None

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
