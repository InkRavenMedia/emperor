from __future__ import annotations

from dataclasses import dataclass

from emperor.linears import LinearLayerConfig
from emperor.neuron._options import NeuronFeedbackOptions

from .validation import FeedbackValidator


@dataclass(frozen=True, slots=True)
class InputReconstructionConfig:
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class PreviousVisitSumConfig:
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class DirectInputGradientConfig:
    injection_weight: float = 0.01
    return_weight: float = 1.0


@dataclass(frozen=True, slots=True)
class IndependentFeedbackConfig:
    reconstruction: LinearLayerConfig | None = None
    memory: LinearLayerConfig | None = None
    synthetic: LinearLayerConfig | None = None

    @property
    def trunk(self) -> None:
        return None

    def readouts(self) -> IndependentFeedbackConfig:
        return self


@dataclass(frozen=True, slots=True)
class SharedFeedbackConfig:
    trunk: LinearLayerConfig
    reconstruction_readout: LinearLayerConfig | None = None
    memory_readout: LinearLayerConfig | None = None
    synthetic_readout: LinearLayerConfig | None = None

    def readouts(self) -> IndependentFeedbackConfig:
        return IndependentFeedbackConfig(
            self.reconstruction_readout, self.memory_readout, self.synthetic_readout
        )


@dataclass(frozen=True, slots=True)
class NeuronFeedbackConfig:
    feedback_option: NeuronFeedbackOptions
    projections: IndependentFeedbackConfig | SharedFeedbackConfig
    reconstruction: InputReconstructionConfig | None = None
    memory: PreviousVisitSumConfig | None = None
    synthetic: DirectInputGradientConfig | None = None

    VALIDATOR = FeedbackValidator

    def validate(self, width: int) -> None:
        self.VALIDATOR.validate(self, width)
