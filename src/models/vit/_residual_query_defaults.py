from typing import Annotated, Any

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    AdditiveDynamicBiasConfig,
    AffineTransformDynamicBiasConfig,
    AntiDynamicDiagonalConfig,
    AttentionGroupingConfig,
    AxisMaskConfig,
    BankExpansionFactorOptions,
    BroadcastSumDynamicWeightConfig,
    BroadcastSumMaskConfig,
    CombinedDynamicDiagonalConfig,
    DecayConfig,
    DiagonalAxisMaskConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    DynamicDiagonalConfig,
    DynamicWeightConfig,
    ExponentialDecayConfig,
    GeneratorDynamicBiasConfig,
    GroupingConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LinearDecayConfig,
    LowRankDynamicWeightConfig,
    LowRankFactorSourceOptions,
    MaskDimensionOptions,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MeanGroupingConfig,
    MeanStdGroupingConfig,
    MultiplicativeDecayConfig,
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    OuterProductMaskConfig,
    PerAxisScoreMaskConfig,
    RMSGroupingConfig,
    SoftWeightedBankDynamicWeightConfig,
    StandardDynamicDiagonalConfig,
    SumGroupingConfig,
    SummaryNormalizationOptions,
    TopSliceAxisMaskConfig,
    WeightedBankDynamicBiasConfig,
    WeightInformedScoreAxisMaskConfig,
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.config import ConfigBase
from emperor.layers import (
    ActivationOptions,
    AttentionResidualConfig,
    LastLayerBiasOptions,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    ResidualConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import adaptive_config_types
from models._adaptive_parameters import BiasOption
from models._projection_model import ProjectionModelOptions

_query = Section(("Recurrent Attention Residual", "Query projection"))
RESIDUAL_QUERY_MODEL_OPTION: Annotated[ProjectionModelOptions | None, _query] = None
RESIDUAL_QUERY_MODEL_CONFIG: Annotated[
    LayerStackConfig | LinearLayerConfig | None, _query
] = None

_query_generator = _query.child("Adaptive generator stack")
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_HIDDEN_DIM: Annotated[int, _query_generator] = (
    32
)
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_NUM_LAYERS: Annotated[int, _query_generator] = 2
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_ACTIVATION: Annotated[
    ActivationOptions, _query_generator
] = ActivationOptions.GELU
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_LAYER_NORM_POSITION: Annotated[
    LayerNormPositionOptions, _query_generator
] = LayerNormPositionOptions.DISABLED
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_NORMALIZATION: Annotated[
    NormalizationOptions, _query_generator
] = NormalizationOptions.RMS_NORM
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_WEIGHTED_RESIDUAL_FLAG: Annotated[
    bool, _query_generator
] = False
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_DROPOUT_PROBABILITY: Annotated[
    float, _query_generator
] = 0.0
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_BIAS_FLAG: Annotated[bool, _query_generator] = (
    True
)
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_LAST_LAYER_BIAS_OPTION: Annotated[
    LastLayerBiasOptions, _query_generator
] = LastLayerBiasOptions.DEFAULT
RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_APPLY_OUTPUT_POSTPROCESSING_FLAG: Annotated[
    bool, _query_generator
] = False

_query_weights = _query.child("Adaptive weights")
RESIDUAL_QUERY_WEIGHT_OPTION_FLAG: Annotated[bool, _query_weights] = True
RESIDUAL_QUERY_WEIGHT_OPTION: Annotated[
    type[DynamicWeightConfig] | None, _query_weights
] = MatrixWeightsMixtureConfig
RESIDUAL_QUERY_WEIGHT_MIXTURE_NUM_EXPERTS: Annotated[int, _query_weights] = 4
RESIDUAL_QUERY_WEIGHT_GENERATOR_STACK_HIDDEN_DIM: Annotated[
    int | None, _query_weights
] = None
RESIDUAL_QUERY_WEIGHT_GENERATOR_STACK_NUM_LAYERS: Annotated[
    int | None, _query_weights
] = None
RESIDUAL_QUERY_GENERATOR_DEPTH: Annotated[int, _query_weights] = 3
RESIDUAL_QUERY_WEIGHT_FACTOR_SOURCE: Annotated[
    LowRankFactorSourceOptions | None, _query_weights
] = None
RESIDUAL_QUERY_WEIGHT_DECAY_OPTION: Annotated[
    type[DecayConfig] | None, _query_weights
] = None
RESIDUAL_QUERY_WEIGHT_DECAY_RATE: Annotated[float, _query_weights] = 0.0
RESIDUAL_QUERY_WEIGHT_DECAY_WARMUP_BATCHES: Annotated[int, _query_weights] = 0
RESIDUAL_QUERY_WEIGHT_NORMALIZATION_OPTION: Annotated[
    WeightNormalizationOptions | None, _query_weights
] = None
RESIDUAL_QUERY_WEIGHT_NORMALIZATION_LEARNABLE_SCALE_FLAG: Annotated[
    bool, _query_weights
] = False
RESIDUAL_QUERY_WEIGHT_SHARE_GENERATOR_FLAG: Annotated[bool, _query_weights] = False
RESIDUAL_QUERY_WEIGHT_NORMALIZATION_POSITION_OPTION: Annotated[
    WeightNormalizationPositionOptions, _query_weights
] = WeightNormalizationPositionOptions.BEFORE_OUTER_PRODUCT
RESIDUAL_QUERY_WEIGHT_BANK_EXPANSION_FACTOR: Annotated[
    BankExpansionFactorOptions, _query_weights
] = BankExpansionFactorOptions.FACTOR_OF_THREE

_query_bias = _query.child("Adaptive bias")
RESIDUAL_QUERY_BIAS_OPTION_FLAG: Annotated[bool, _query_bias] = False
RESIDUAL_QUERY_BIAS_OPTION: Annotated[BiasOption | None, _query_bias] = None
RESIDUAL_QUERY_BIAS_MIXTURE_NUM_EXPERTS: Annotated[int, _query_bias] = 4
RESIDUAL_QUERY_BIAS_GENERATOR_STACK_HIDDEN_DIM: Annotated[int | None, _query_bias] = (
    None
)
RESIDUAL_QUERY_BIAS_GENERATOR_STACK_NUM_LAYERS: Annotated[int | None, _query_bias] = (
    None
)
RESIDUAL_QUERY_BIAS_DECAY_OPTION: Annotated[type[DecayConfig] | None, _query_bias] = (
    None
)
RESIDUAL_QUERY_BIAS_DECAY_RATE: Annotated[float, _query_bias] = 0.0
RESIDUAL_QUERY_BIAS_DECAY_WARMUP_BATCHES: Annotated[int, _query_bias] = 0
RESIDUAL_QUERY_BIAS_BANK_EXPANSION_FACTOR: Annotated[
    BankExpansionFactorOptions, _query_bias
] = BankExpansionFactorOptions.FACTOR_OF_TWO

_query_diagonal = _query.child("Adaptive diagonal")
RESIDUAL_QUERY_DIAGONAL_OPTION_FLAG: Annotated[bool, _query_diagonal] = False
RESIDUAL_QUERY_DIAGONAL_OPTION: Annotated[
    type[DynamicDiagonalConfig] | None, _query_diagonal
] = None
RESIDUAL_QUERY_DIAGONAL_OUTPUT_ACTIVATION: Annotated[
    ActivationOptions, _query_diagonal
] = ActivationOptions.DISABLED

_query_mask = _query.child("Adaptive mask")
RESIDUAL_QUERY_MASK_OPTION_FLAG: Annotated[bool, _query_mask] = False
RESIDUAL_QUERY_ROW_MASK_OPTION: Annotated[type[AxisMaskConfig] | None, _query_mask] = (
    None
)
RESIDUAL_QUERY_MASK_THRESHOLD: Annotated[float, _query_mask] = 0.5
RESIDUAL_QUERY_MASK_FLOOR: Annotated[float, _query_mask] = 0.0
RESIDUAL_QUERY_MASK_TRANSITION_WIDTH: Annotated[float, _query_mask] = 0.1
RESIDUAL_QUERY_MASK_SURROGATE_SCALE: Annotated[float, _query_mask] = 10.0
RESIDUAL_QUERY_MASK_DIMENSION_OPTION: Annotated[MaskDimensionOptions, _query_mask] = (
    MaskDimensionOptions.COLUMN
)

_query_grouping = _query.child("Adaptive grouping")
RESIDUAL_QUERY_GROUPING_SCOPE: Annotated[
    AdaptiveParameterGroupingScopeOptions | None, _query_grouping
] = None
RESIDUAL_QUERY_GROUP_COUNT: Annotated[int | None, _query_grouping] = None
RESIDUAL_QUERY_CHUNK_SIZE: Annotated[int | None, _query_grouping] = None
RESIDUAL_QUERY_GROUPING_SEQUENCE_LENGTH: Annotated[int | None, _query_grouping] = None
RESIDUAL_QUERY_GROUPING_INPUT_ORDER: Annotated[
    AdaptiveParameterInputOrderOptions | None, _query_grouping
] = None
RESIDUAL_QUERY_GROUPING_METHOD: Annotated[
    type[GroupingConfig] | None, _query_grouping
] = None
RESIDUAL_QUERY_GROUPING_SUMMARY_NORMALIZATION: Annotated[
    SummaryNormalizationOptions | None, _query_grouping
] = None
RESIDUAL_QUERY_GROUPING_MODEL_CONFIG: Annotated[ConfigBase | None, _query_grouping] = (
    None
)
RESIDUAL_QUERY_GROUPING_ATTENTION_HIDDEN_DIM: Annotated[int | None, _query_grouping] = (
    None
)
RESIDUAL_QUERY_GROUPING_RMS_NORM_EPSILON: Annotated[float | None, _query_grouping] = (
    None
)

_QUERY_CLASSES = (
    AdditiveDynamicBiasConfig,
    AffineTransformDynamicBiasConfig,
    AntiDynamicDiagonalConfig,
    AttentionGroupingConfig,
    BroadcastSumDynamicWeightConfig,
    BroadcastSumMaskConfig,
    CombinedDynamicDiagonalConfig,
    DiagonalAxisMaskConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    ExponentialDecayConfig,
    GeneratorDynamicBiasConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LinearDecayConfig,
    LowRankDynamicWeightConfig,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MeanGroupingConfig,
    MeanStdGroupingConfig,
    MultiplicativeDecayConfig,
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    OuterProductMaskConfig,
    PerAxisScoreMaskConfig,
    RMSGroupingConfig,
    SoftWeightedBankDynamicWeightConfig,
    StandardDynamicDiagonalConfig,
    SumGroupingConfig,
    TopSliceAxisMaskConfig,
    WeightedBankDynamicBiasConfig,
    WeightInformedScoreAxisMaskConfig,
)


def declare_query_defaults(namespace: dict[str, Any]) -> None:
    for key, annotation in __annotations__.items():
        if key.startswith("RESIDUAL_QUERY_"):
            namespace[key] = globals()[key]
            namespace["__annotations__"][key] = annotation
    for option in _QUERY_CLASSES:
        namespace.setdefault(option.__name__, option)


def declare_recurrent_residual_defaults(
    namespace: dict[str, Any], section: Section
) -> None:
    for key, annotation, default in (
        ("RECURRENT_RESIDUAL_CONNECTION_OPTION", type[ResidualConfig] | None, None),
        ("RECURRENT_RESIDUAL_MODEL_FLAG", bool, False),
        ("RECURRENT_RESIDUAL_SHARE_MODEL_FLAG", bool, False),
        ("RECURRENT_RESIDUAL_BLOCK_SIZE", int | None, None),
        ("RECURRENT_RESIDUAL_RMS_NORM_EPSILON", float | None, None),
    ):
        namespace[key] = default
        namespace["__annotations__"][key] = Annotated[annotation, section]


def declare_query_controls(namespace: dict[str, Any]) -> None:
    namespace.setdefault("_CONFIG_OBJECT_TYPES", {})["RESIDUAL_QUERY_MODEL_CONFIG"] = (
        adaptive_config_types()
    )
    namespace.setdefault("_CONFIG_ENUM_CHOICES", {})["RESIDUAL_QUERY_MODEL_OPTION"] = (
        ProjectionModelOptions.LINEAR,
        ProjectionModelOptions.LINEAR_STACK,
        ProjectionModelOptions.ADAPTIVE_LINEAR,
    )
    generated = {
        "RECURRENT_FLAG": (True,),
        "RECURRENT_RESIDUAL_CONNECTION_OPTION": (AttentionResidualConfig,),
        "RECURRENT_RESIDUAL_MODEL_FLAG": (True,),
    }
    rules = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    rules["RECURRENT_RESIDUAL_SHARE_MODEL_FLAG"] = generated
    rules["RESIDUAL_QUERY_MODEL_OPTION"] = generated
    rules["RESIDUAL_QUERY_MODEL_CONFIG"] = {
        **generated,
        "RESIDUAL_QUERY_MODEL_OPTION": (None,),
    }
    for key in namespace:
        if key.startswith("RESIDUAL_QUERY_") and not key.startswith(
            ("RESIDUAL_QUERY_MODEL_", "RESIDUAL_QUERY_STACK_")
        ):
            rules[key] = {
                "RESIDUAL_QUERY_MODEL_OPTION": (ProjectionModelOptions.ADAPTIVE_LINEAR,)
            }
