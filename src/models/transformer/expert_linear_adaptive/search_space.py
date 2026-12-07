from emperor.augmentations.adaptive_parameters import (
    AdditiveDynamicBiasConfig,
    AffineTransformDynamicBiasConfig,
    AntiDynamicDiagonalConfig,
    AxisMaskConfig,
    BroadcastSumDynamicWeightConfig,
    BroadcastSumMaskConfig,  # noqa: F401
    CombinedDynamicDiagonalConfig,
    DiagonalAxisMaskConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    DynamicDiagonalConfig,
    DynamicWeightConfig,
    GeneratorDynamicBiasConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    MatrixWeightsMixtureConfig,  # noqa: F401
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    OuterProductMaskConfig,
    PerAxisScoreMaskConfig,
    SoftWeightedBankDynamicWeightConfig,
    StandardDynamicDiagonalConfig,
    TopSliceAxisMaskConfig,
    WeightedBankDynamicBiasConfig,
    WeightInformedScoreAxisMaskConfig,
)
from emperor.layers import (
    ActivationOptions,
    LayerNormPositionOptions,
    NormalizationOptions,
)
from models._adaptive_parameters import BiasOption

SEARCH_SPACE_LEARNING_RATE: list[float] = [0.5, 1.0, 2.0]
SEARCH_SPACE_MODEL_DIM: list[int] = [64, 128, 256]
SEARCH_SPACE_ENCODER_NUM_LAYERS: list[int] = [2, 3, 4]
SEARCH_SPACE_DECODER_NUM_LAYERS: list[int] = [2, 3, 4]
SEARCH_SPACE_ATTN_NUM_HEADS: list[int] = [2, 4, 8]
SEARCH_SPACE_FF_STACK_HIDDEN_DIM: list[int] = [256, 512, 1024]
SEARCH_SPACE_NUM_EXPERTS: list[int] = [4, 8]
SEARCH_SPACE_TOP_K: list[int] = [1, 2]
SEARCH_SPACE_ENCODER_LAYER_NORM_POSITION: list[LayerNormPositionOptions] = [
    LayerNormPositionOptions.BEFORE,
    LayerNormPositionOptions.AFTER,
]
SEARCH_SPACE_ENCODER_NORMALIZATION: list[NormalizationOptions] = list(
    NormalizationOptions
)
SEARCH_SPACE_DECODER_LAYER_NORM_POSITION: list[LayerNormPositionOptions] = (
    SEARCH_SPACE_ENCODER_LAYER_NORM_POSITION
)
SEARCH_SPACE_DECODER_NORMALIZATION: list[NormalizationOptions] = list(
    NormalizationOptions
)
SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_WEIGHT_OPTION: list[
    type[DynamicWeightConfig] | None
] = [
    None,
    OuterProductDynamicWeightConfig,
    BroadcastSumDynamicWeightConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    SoftWeightedBankDynamicWeightConfig,
]

SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_WEIGHT_SHARE_GENERATOR_FLAG: list[bool] = [
    False,
    True,
]
SEARCH_SPACE_ATTENTION_EXPERT_ADAPTIVE_WEIGHT_OPTION: list[
    type[DynamicWeightConfig] | None
] = SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_WEIGHT_OPTION

SEARCH_SPACE_ATTENTION_EXPERT_ADAPTIVE_WEIGHT_SHARE_GENERATOR_FLAG: list[bool] = (
    SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_WEIGHT_SHARE_GENERATOR_FLAG
)
SEARCH_SPACE_FEED_FORWARD_ADAPTIVE_WEIGHT_OPTION: list[
    type[DynamicWeightConfig] | None
] = SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_WEIGHT_OPTION

SEARCH_SPACE_FEED_FORWARD_ADAPTIVE_WEIGHT_SHARE_GENERATOR_FLAG: list[bool] = (
    SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_WEIGHT_SHARE_GENERATOR_FLAG
)
SEARCH_SPACE_ROUTER_ADAPTIVE_WEIGHT_OPTION: list[type[DynamicWeightConfig] | None] = [
    None,
    BroadcastSumDynamicWeightConfig,
    OuterProductDynamicWeightConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    SoftWeightedBankDynamicWeightConfig,
]
SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_BIAS_OPTION: list[BiasOption | None] = [
    None,
    AffineTransformDynamicBiasConfig,
    AdditiveDynamicBiasConfig(gate_activation=ActivationOptions.DISABLED),
    GeneratorDynamicBiasConfig,
    MultiplicativeDynamicBiasConfig(gate_activation=ActivationOptions.DISABLED),
    MultiplicativeDynamicBiasConfig(gate_activation=ActivationOptions.SIGMOID),
    MultiplicativeDynamicBiasConfig(gate_activation=ActivationOptions.TANH),
    WeightedBankDynamicBiasConfig,
]
SEARCH_SPACE_ATTENTION_EXPERT_ADAPTIVE_BIAS_OPTION: list[BiasOption | None] = (
    SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_BIAS_OPTION
)
SEARCH_SPACE_ROUTER_ADAPTIVE_BIAS_OPTION: list[BiasOption | None] = (
    SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_BIAS_OPTION
)
SEARCH_SPACE_FEED_FORWARD_ADAPTIVE_BIAS_OPTION: list[BiasOption | None] = (
    SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_BIAS_OPTION
)
SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_DIAGONAL_OPTION: list[
    type[DynamicDiagonalConfig] | None
] = [
    None,
    StandardDynamicDiagonalConfig,
    AntiDynamicDiagonalConfig,
    CombinedDynamicDiagonalConfig,
]
SEARCH_SPACE_ATTENTION_EXPERT_ADAPTIVE_DIAGONAL_OPTION: list[
    type[DynamicDiagonalConfig] | None
] = SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_DIAGONAL_OPTION
SEARCH_SPACE_ROUTER_ADAPTIVE_DIAGONAL_OPTION: list[
    type[DynamicDiagonalConfig] | None
] = SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_DIAGONAL_OPTION
SEARCH_SPACE_FEED_FORWARD_ADAPTIVE_DIAGONAL_OPTION: list[
    type[DynamicDiagonalConfig] | None
] = SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_DIAGONAL_OPTION
SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_ROW_MASK_OPTION: list[
    type[AxisMaskConfig] | None
] = [
    None,
    DiagonalAxisMaskConfig,
    OuterProductMaskConfig,
    PerAxisScoreMaskConfig,
    TopSliceAxisMaskConfig,
    WeightInformedScoreAxisMaskConfig,
]
SEARCH_SPACE_ATTENTION_EXPERT_ADAPTIVE_ROW_MASK_OPTION: list[
    type[AxisMaskConfig] | None
] = SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_ROW_MASK_OPTION
SEARCH_SPACE_ROUTER_ADAPTIVE_ROW_MASK_OPTION: list[type[AxisMaskConfig] | None] = (
    SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_ROW_MASK_OPTION
)
SEARCH_SPACE_FEED_FORWARD_ADAPTIVE_ROW_MASK_OPTION: list[
    type[AxisMaskConfig] | None
] = SEARCH_SPACE_ATTENTION_PROJECTION_ADAPTIVE_ROW_MASK_OPTION

# Embedding and output normalization
SEARCH_SPACE_ENCODER_OUTPUT_NORMALIZATION: list = list(NormalizationOptions)
SEARCH_SPACE_DECODER_OUTPUT_NORMALIZATION: list = list(NormalizationOptions)
