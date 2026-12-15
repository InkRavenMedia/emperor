from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.layers import LayerState
from emperor.neuron._trace import NeuronClusterTraceStep

from .sequence_tokens import SequenceTokens
from .sequence_visits import SequenceBranch

if TYPE_CHECKING:
    from torch import nn

    from emperor.neuron._learning import LocalLearningPass
    from emperor.neuron._neuron.core import Neuron

    from .sequence_visits import SequenceVisits


class MemoryGates:
    def __init__(self) -> None:
        self._visited: set[tuple[str, int]] = set()
        self._senders: list[tuple[list[int], Tensor, Tensor]] = []

    def defer(self, samples: list[int], rows: Tensor, gates: Tensor) -> Tensor:
        self._senders.append((samples, rows, gates))
        return gates.detach()

    def connect(
        self, groups: dict[str, list[tuple[int, int]]], probabilities: Tensor
    ) -> None:
        receivers = {
            (name, sample)
            for name, selections in groups.items()
            for sample, _ in selections
        }
        revisits = {row for _, row in self._visited.intersection(receivers)}
        self._visited.update(receivers)
        for samples, rows, gates in self._senders:
            if not revisits.isdisjoint(samples):
                probabilities[rows] = gates.to(probabilities.dtype)
        self._senders.clear()


@dataclass(frozen=True)
class LocalBranch(SequenceBranch):
    readiness: nn.Module | None
    relative_error: Tensor | None


@dataclass
class LocalRound:
    number: int
    probabilities: Tensor
    coordinates: Tensor
    valid: Tensor
    escapes: Tensor
    branches: list[LocalBranch]
    mixture: SequenceTokens
    loss: Tensor | None = None

    @classmethod
    def process(
        cls,
        visits: SequenceVisits,
        learning: LocalLearningPass,
        number: int,
        tokens: SequenceTokens,
        active: Tensor,
        probabilities: Tensor,
        coordinates: Tensor,
        history: list[SequenceTokens],
        gates: MemoryGates | None = None,
    ) -> LocalRound:
        groups, valid, escapes = visits.routing.group_valid_process_calls(
            coordinates, active
        )
        if number == 1 and not valid.any(dim=1).all():
            raise ValueError("Local routing requires a real entry receiver per sample.")
        if gates is not None:
            gates.connect(groups, probabilities)
        weights = probabilities.detach()
        relay = (weights * escapes).sum(1)
        mixture = replace(tokens, hidden=tokens.hidden.detach() * relay[:, None, None])
        current = cls(number, weights, coordinates, valid, escapes, [], mixture)
        for name, selections in groups.items():
            rows, slots = torch.tensor(selections, device=coordinates.device).unbind(1)
            neuron = visits.owner.cluster[name]
            incoming = tokens.rows(rows)
            edge = incoming.hidden * probabilities[rows, slots, None, None]
            with learning.visit(neuron, rows, edge, ~incoming.padding) as local_input:
                local = replace(incoming, hidden=local_input)
                output, loss = cls.__process_receiver(
                    visits, neuron, local, history, rows
                )
            relative_error = None
            if (
                neuron.readiness is not None
                and neuron.training
                and torch.is_grad_enabled()
            ):
                relative_error = learning.reconstruction_error()
            current.branches.append(
                LocalBranch(rows, slots, output, neuron.readiness, relative_error)
            )
            current.mixture.hidden.index_add_(0, rows, output.hidden.detach())
            current.loss = LayerState.sum_losses(current.loss, loss)
            visits.routing.record_routed_training_call(neuron)
            visits.context.called_neuron_names.add(name)
        return current

    @staticmethod
    def __process_receiver(
        visits: SequenceVisits,
        neuron: Neuron,
        incoming: SequenceTokens,
        history: list[SequenceTokens],
        rows: Tensor,
    ) -> tuple[SequenceTokens, Tensor | None]:
        if visits.owner.sequence_routing_mode is None:
            signal = incoming.hidden.squeeze(1)
            output = visits.routing.process_neuron(neuron, signal, visits.context)
            if output.shape != signal.shape:
                raise ValueError("Local routing requires unchanged signal dimensions.")
            return replace(incoming, hidden=output.unsqueeze(1)), None
        result = visits.process_neuron(neuron, incoming)
        if result.sequence_expansions or result.hidden.shape != incoming.hidden.shape:
            raise ValueError("Local routing requires unchanged token positions.")
        result = SequenceTokens.read_history(neuron, result, history, rows)
        return SequenceTokens.from_state(result, preserve_positions=True), result.loss

    def trace(
        self, winner: Tensor, selected: Tensor, halted: Tensor, active: Tensor
    ) -> NeuronClusterTraceStep:
        step = NeuronClusterTraceStep.capture(
            self.probabilities,
            self.coordinates,
            self.valid,
            self.escapes,
            winner,
            halted,
            active,
        )
        step.exit_branch_indices = selected.masked_fill(active | ~self.valid.any(1), -1)
        return step
