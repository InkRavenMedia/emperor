from enum import Enum


class LowRankFactorSourceOptions(Enum):
    GENERATED = 1
    SHARED_PARAMETER = 2


class AdaptiveParameterGroupingScopeOptions(Enum):
    ROWS = 1
    SEQUENCE = 2


class AdaptiveParameterInputOrderOptions(Enum):
    BATCH_FIRST = 0
    SEQUENCE_FIRST = 1


class BankExpansionFactorOptions(Enum):
    DISABLED = 0
    FACTOR_OF_ONE = 1
    FACTOR_OF_TWO = 2
    FACTOR_OF_THREE = 3
    FACTOR_OF_FOUR = 4


class MaskDimensionOptions(Enum):
    ROW = 0
    COLUMN = 1
