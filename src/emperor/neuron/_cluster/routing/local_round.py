from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from emperor.layers import LayerState
from emperor.neuron._trace import NeuronClusterTraceStep

from .sequence_tokens import SequenceTokens
from .sequence_visits import SequenceBranch

if TYPE_CHECKING:
    from emperor.layers import LayerStack
    from emperor.linears import LinearAbstract
    from emperor.neuron._learning import LocalLearningPass
    from emperor.neuron._neuron.core import Neuron

    from .sequence_visits import SequenceVisits


class SenderGates:
    def __init__(self, *, revisits_only: bool) -> None:
        self.revisits_only = revisits_only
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
        eligible = receivers
        if self.revisits_only:
            eligible = self._visited.intersection(receivers)
            self._visited.update(receivers)
        credited = {row for _, row in eligible}
        for samples, rows, gates in self._senders:
            if not credited.isdisjoint(samples):
                probabilities[rows] = gates.to(probabilities.dtype)
        self._senders.clear()


class ReceiverVersion(nn.Module):
    def __init__(self, neuron: Neuron) -> None:
        super().__init__()
        self.neuron = neuron

    def evaluate(
        self,
        visits: SequenceVisits,
        incoming: SequenceTokens,
        history: list[SequenceTokens],
        rows: Tensor,
    ) -> tuple[SequenceTokens, Tensor | None]:
        version = {
            name: parameter.clone() if self.neuron.training else parameter.detach()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
            and name.startswith(("neuron.nucleus.", "neuron.sequence_compressor."))
        }
        return torch.func.functional_call(
            self, version, (visits, incoming, history, rows)
        )

    def forward(
        self,
        visits: SequenceVisits,
        incoming: SequenceTokens,
        history: list[SequenceTokens],
        rows: Tensor,
    ) -> tuple[SequenceTokens, Tensor | None]:
        return self.process(visits, self.neuron, incoming, history, rows)

    @staticmethod
    def process(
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


@dataclass(frozen=True)
class LocalBranch(SequenceBranch):
    readiness: LinearAbstract | LayerStack | None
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

    @cached_property
    def winner(self) -> Tensor:
        return self.probabilities.argmax(1)

    @cached_property
    def winning_valid(self) -> Tensor:
        # A local output can come from an occupied runner-up on escape.
        # Only the routing winner can keep a trajectory alive.
        return self.valid.gather(1, self.winner[:, None]).squeeze(1)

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
        gates: SenderGates | None = None,
    ) -> LocalRound:
        groups = visits.routing.group_valid_process_calls(coordinates, active)
        if number == 1 and not groups.valid.any(dim=1).all():
            raise ValueError("Local routing requires a real entry receiver per sample.")
        if gates is not None:
            sendable = {
                name: selections
                for name, selections in groups.selections.items()
                if visits.owner.cluster[name].training
                or not learning.versioned(visits.owner.cluster[name])
            }
            gates.connect(sendable, probabilities)
        weights = probabilities.detach()
        relay = (weights * groups.escapes).sum(1)
        mixture = replace(tokens, hidden=tokens.hidden.detach() * relay[:, None, None])
        current = cls(
            number, weights, coordinates, groups.valid, groups.escapes, [], mixture
        )
        for name, rows, slots in groups.indices(coordinates.device):
            neuron = visits.owner.cluster[name]
            incoming = tokens.rows(rows)
            edge = incoming.hidden * probabilities[rows, slots, None, None]
            with learning.visit(neuron, rows, edge, ~incoming.padding) as local_input:
                local = replace(incoming, hidden=local_input)
                if learning.versioned(neuron):
                    output, loss = ReceiverVersion(neuron).evaluate(
                        visits, local, history, rows
                    )
                else:
                    output, loss = ReceiverVersion.process(
                        visits, neuron, local, history, rows
                    )
            relative_error = None
            if neuron.readiness is not None and learning.collecting(neuron):
                relative_error = learning.reconstruction_error()
            current.branches.append(
                LocalBranch(rows, slots, output, neuron.readiness, relative_error)
            )
            current.mixture.hidden.index_add_(0, rows, output.hidden.detach())
            current.loss = LayerState.sum_losses(current.loss, loss)
            visits.routing.record_routed_training_call(neuron)
            visits.context.called_neuron_names.add(name)
        return current

    def trace(
        self, selected: Tensor, halted: Tensor, active: Tensor
    ) -> NeuronClusterTraceStep:
        step = NeuronClusterTraceStep.capture(
            self.probabilities,
            self.coordinates,
            self.valid,
            self.escapes,
            self.winner,
            halted,
            active,
        )
        real = self.valid.gather(1, selected[:, None]).squeeze(1)
        step.exit_branch_indices = selected.masked_fill(active | ~real, -1)
        return step
