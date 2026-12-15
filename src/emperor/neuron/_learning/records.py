from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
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
    memory_valid: Tensor | None = None

    @cached_property
    def reconstruction_error(self) -> Tensor | None:
        prediction = self.predictions.reconstruction
        if prediction is None:
            return None
        difference = prediction - self.input.detach()
        return difference.masked_fill(~self.valid[..., None], 0).square()

    def relative_error(self) -> Tensor:
        error = self.reconstruction_error
        if error is None:
            raise RuntimeError("Readiness requires a reconstruction prediction.")
        energy = self.input.detach().masked_fill(~self.valid[..., None], 0).square()
        return error.detach().sum((1, 2)) / (energy.sum((1, 2)) + 1e-8)
