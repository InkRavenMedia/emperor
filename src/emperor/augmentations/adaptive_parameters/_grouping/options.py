from enum import Enum


class AdaptiveParameterGroupingScopeOptions(Enum):
    ROWS = 1
    SEQUENCE = 2


class AdaptiveParameterInputOrderOptions(Enum):
    BATCH_FIRST = 0
    SEQUENCE_FIRST = 1


class SummaryNormalizationOptions(Enum):
    DISABLED = 0
    RMS_NORM = 1
