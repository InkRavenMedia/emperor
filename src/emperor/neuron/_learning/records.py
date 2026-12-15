from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from torch import Tensor

if TYPE_CHECKING:
    from emperor.neuron._feedback import FeedbackOutput, NeuronFeedbackConfig
    from emperor.neuron._neuron.core import Neuron


@dataclass
class ActiveVisit:
    neuron: Neuron
    restored: Tensor | None = None

    def capture(self, neuron: Neuron, output: Tensor) -> None:
        if neuron is not self.neuron:
            return
        if self.restored is not None:
            raise RuntimeError("The same visit produced two Nucleus responses.")
        self.restored = output


@dataclass(frozen=True)
class VisitFeedback:
    config: NeuronFeedbackConfig
    edge: Tensor
    input: Tensor
    restored: Tensor
    local: Tensor
    valid: Tensor
    predictions: FeedbackOutput
    reconstruction_error: Tensor
    memory_valid: Tensor | None = None

    def relative_error(self) -> Tensor:
        energy = self.input.detach().masked_fill(~self.valid[..., None], 0).square()
        return self.reconstruction_error.detach().sum((1, 2)) / (
            energy.sum((1, 2)) + 1e-8
        )
