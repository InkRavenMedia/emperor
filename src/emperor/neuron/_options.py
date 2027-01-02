from enum import Enum

from emperor.config import BaseOptions


class NeuronFeedbackOptions(BaseOptions):
    DISABLED = 0
    RECONSTRUCTION = 1
    MEMORY = 2
    SYNTHETIC = 3
    ALL = 4

    @property
    def uses_reconstruction(self) -> bool:
        return self in (self.RECONSTRUCTION, self.ALL)

    @property
    def uses_memory(self) -> bool:
        return self in (self.MEMORY, self.ALL)

    @property
    def uses_synthetic(self) -> bool:
        return self in (self.SYNTHETIC, self.ALL)


class NeuronUpdateOptions(BaseOptions):
    BATCH = 0
    PER_VISIT = 1


class NeuronSequenceRoutingOptions(Enum):
    SEQUENTIAL = "sequential"
    LEARNED = "learned"


class NeuronHaltingOwnerOptions(Enum):
    CLUSTER = "cluster"
    WINNING_NEURON = "winning_neuron"


class NeuronHaltingGranularityOptions(Enum):
    SEQUENCE = "sequence"
    TOKEN = "token"


class TerminalRangeOptions(Enum):
    ONE = 1
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8


class TerminalConnectionShapeOptions(Enum):
    BOX = "box"
    CROSS = "cross"
    SPHERE = "sphere"
    DIAGONAL = "diagonal"
    CROSS_DIAGONAL = "cross_diagonal"


class TerminalRoutingTreeDepthOptions(Enum):
    TWO = 2
    THREE = 3
