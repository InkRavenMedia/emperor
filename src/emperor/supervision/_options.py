from emperor.config import BaseOptions


class SupervisionOptions(BaseOptions):
    EMBEDDING_RECONSTRUCTION = 1
    CLASSIFICATION_CONSISTENCY = 2
    RELATIONAL_DISTILLATION = 3
    FUTURE_PREDICTION = 4
    DIFFICULTY_PREDICTION = 5
    COMPRESSION_DISTILLATION = 6
    JACOBIAN_MATCHING = 7
    IMPROVEMENT_PREDICTION = 8
    NEURON_COOPERATION = 9
    AUXILIARY_TASK_DISCOVERY = 10
    SIMILARITY_PRESERVING_ROUTING = 11


class MaskingOptions(BaseOptions):
    SPATIAL = 1
    TOKENS = 2
    SPAN = 3
    FEATURES = 4


class MaskingScopeOptions(BaseOptions):
    INPUT = 1
    LOCAL = 2


class TeacherOptions(BaseOptions):
    SHARED = 1
    EMA = 2


class GradientOptions(BaseOptions):
    STUDENT = 1
    BOTH = 2


class PredictorOptions(BaseOptions):
    DIRECT = 1
    LINEAR = 2
    MLP = 3
    RESIDUAL = 4


class FrequencyOptions(BaseOptions):
    EVERY = 1
    LAST = 2
    SELECTED = 3
    INTERVAL = 4
    RANDOM = 5


class ReductionOptions(BaseOptions):
    MEAN = 1
    SUM = 2
    WEIGHTED_MEAN = 3
    LAST = 4


class TargetOptions(BaseOptions):
    CURRENT = 1
    NEXT = 2
    FUTURE = 3
    FINAL = 4
    LAST_K_AVERAGE = 5
    WEIGHTED_FUTURE = 6
    LABELS = 7


class RelationOptions(BaseOptions):
    DISTANCE = 1
    COSINE = 2
    ANGLE = 3
