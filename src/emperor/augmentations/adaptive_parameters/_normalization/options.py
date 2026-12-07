from enum import Enum


class WeightNormalizationOptions(Enum):
    DISABLED = 0
    CLAMP = 1
    L2_SCALE = 2
    SOFT_CLAMP = 3
    RMS = 4
    SIGMOID_SCALE = 5
    SOFTSIGN = 6


class WeightNormalizationPositionOptions(Enum):
    DISABLED = 0
    BEFORE_OUTER_PRODUCT = 1
    AFTER_OUTER_PRODUCT = 2
    AFTER_DEPTH_SUM = 3
