from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Final, Protocol, TypeVar

from emperor.augmentations.adaptive_parameters import (
    AdditiveDynamicBiasConfig,
    AxisMaskConfig,
    BankExpansionFactorOptions,
    BroadcastSumDynamicWeightConfig,
    DecayConfig,
    DiagonalAxisMaskConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    DynamicBiasConfig,
    DynamicDiagonalConfig,
    DynamicWeightConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    LowRankFactorSourceOptions,
    MaskDimensionOptions,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    PerAxisScoreMaskConfig,
    SoftWeightedBankDynamicWeightConfig,
    TopSliceAxisMaskConfig,
    WeightedBankDynamicBiasConfig,
    WeightInformedScoreAxisMaskConfig,
    WeightNormalizationConfig,
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.layers import ActivationOptions, LayerStackConfig

BiasOption = (
    type[DynamicBiasConfig]
    | AdditiveDynamicBiasConfig
    | MultiplicativeDynamicBiasConfig
)


@dataclass(frozen=True, slots=True)
class MixtureGeneration:
    num_experts: int | None = None
    router_model_config: LayerStackConfig | None = None


@dataclass(frozen=True, slots=True)
class WeightGeneration:
    factor_source: LowRankFactorSourceOptions | None = None
    input_factor_model_config: LayerStackConfig | None = None
    output_factor_model_config: LayerStackConfig | None = None
    coefficient_model_config: LayerStackConfig | None = None
    num_experts: int | None = None
    router_model_config: LayerStackConfig | None = None


class _Mixture(Protocol):
    num_experts: Final[int | None]
    router_model_config: Final[LayerStackConfig | None]


class _Generation(Protocol):
    factor_source: Final[LowRankFactorSourceOptions | None]
    input_factor_model_config: Final[LayerStackConfig | None]
    output_factor_model_config: Final[LayerStackConfig | None]
    coefficient_model_config: Final[LayerStackConfig | None]
    num_experts: Final[int | None]
    router_model_config: Final[LayerStackConfig | None]


class _MaskDimensions(Protocol):
    @property
    def mask_dimension_option(self) -> MaskDimensionOptions: ...

    @property
    def mask_transition_width(self) -> float: ...


class MaskOptions(_MaskDimensions, Protocol):
    row_mask_option: Final[type[AxisMaskConfig] | None]
    mask_threshold: Final[float]
    mask_surrogate_scale: Final[float]
    mask_floor: Final[float]


class ScopedMaskOptions(Protocol):
    dimension_option: Final[MaskDimensionOptions]
    transition_width: Final[float]
    threshold: Final[float]
    surrogate_scale: Final[float]
    floor: Final[float]


class _ScopedDimensions:
    def __init__(self, options: ScopedMaskOptions) -> None:
        self.options = options

    @property
    def mask_dimension_option(self) -> MaskDimensionOptions:
        return self.options.dimension_option

    @property
    def mask_transition_width(self) -> float:
        return self.options.transition_width


def build_weight_config(
    weight_option: type[DynamicWeightConfig] | None,
    *,
    generation: _Generation | None = None,
    build_generation: Callable[[], _Generation | None] | None = None,
    generator_depth: int,
    decay_option: type[DecayConfig] | None,
    decay_rate: float,
    decay_warmup_batches: int,
    normalization_option: WeightNormalizationOptions | None,
    normalization_learnable_scale_flag: bool = False,
    share_generator_flag: bool | None = None,
    normalization_position_option: WeightNormalizationPositionOptions,
    bank_expansion_factor: BankExpansionFactorOptions,
    model_config: LayerStackConfig | None = None,
    shared_model_config: LayerStackConfig | None = None,
) -> DynamicWeightConfig | None:
    if weight_option is None:
        return None
    if (
        weight_option
        in (
            LayeredWeightedBankDynamicWeightConfig,
            SoftWeightedBankDynamicWeightConfig,
            MatrixWeightsMixtureConfig,
        )
        and normalization_option is not None
    ):
        raise ValueError(
            f"{weight_option.__name__} does not support weight normalization; "
            f"normalization_option={normalization_option!r} is not a supported combination."
        )
    if generation is None and build_generation is not None:
        generation = build_generation()
    decay_config = (
        decay_option(decay_rate, decay_warmup_batches)
        if decay_option is not None
        else None
    )
    if weight_option is MatrixWeightsMixtureConfig:
        if generation is None:
            generation = WeightGeneration()
        return MatrixWeightsMixtureConfig(
            decay_config=decay_config,
            model_config=generation.router_model_config or model_config,
            num_experts=generation.num_experts,
        )
    if (
        weight_option is LayeredWeightedBankDynamicWeightConfig
        or weight_option is SoftWeightedBankDynamicWeightConfig
    ):
        return weight_option(
            generator_depth=generator_depth,
            decay_config=decay_config,
            model_config=model_config,
            bank_expansion_factor=bank_expansion_factor,
        )
    if weight_option is DiagonallyModulatedLowRankDynamicWeightConfig:
        if generation is None:
            generation = WeightGeneration()
        normalization_config = _normalization_config(
            normalization_option, normalization_learnable_scale_flag
        )
        factor_source = generation.factor_source
        if factor_source is None:
            factor_source = LowRankFactorSourceOptions.GENERATED
        coefficient_model_config = generation.coefficient_model_config
        if coefficient_model_config is None:
            coefficient_model_config = model_config or shared_model_config
        return DiagonallyModulatedLowRankDynamicWeightConfig(
            generator_depth=generator_depth,
            decay_config=decay_config,
            model_config=model_config,
            normalization_config=normalization_config,
            share_generator_flag=share_generator_flag,
            factor_source=factor_source,
            input_factor_model_config=generation.input_factor_model_config,
            output_factor_model_config=generation.output_factor_model_config,
            coefficient_model_config=coefficient_model_config,
        )
    if weight_option in (
        OuterProductDynamicWeightConfig,
        BroadcastSumDynamicWeightConfig,
        LowRankDynamicWeightConfig,
    ):
        normalization_position = (
            normalization_position_option
            if weight_option is OuterProductDynamicWeightConfig
            else WeightNormalizationPositionOptions.DISABLED
        )
        return weight_option(
            generator_depth=generator_depth,
            decay_config=decay_config,
            model_config=model_config,
            normalization_config=_normalization_config(
                normalization_option,
                normalization_learnable_scale_flag,
                normalization_position,
            ),
            share_generator_flag=share_generator_flag,
        )
    if weight_option is HypernetworkDynamicWeightConfig:
        normalization_config = _normalization_config(
            normalization_option, normalization_learnable_scale_flag
        )
        return weight_option(
            generator_depth=generator_depth,
            decay_config=decay_config,
            model_config=model_config,
            normalization_config=normalization_config,
        )
    return weight_option(
        generator_depth=generator_depth,
        decay_config=decay_config,
        model_config=model_config,
    )


def build_bias_config(
    bias_option: BiasOption | None,
    *,
    generation: _Mixture | None = None,
    build_generation: Callable[[], _Mixture] | None = None,
    decay_option: type[DecayConfig] | None,
    decay_rate: float,
    decay_warmup_batches: int,
    bank_expansion_factor: BankExpansionFactorOptions,
    model_config: LayerStackConfig | None = None,
) -> DynamicBiasConfig | None:
    if bias_option is None:
        return None
    decay_config = (
        decay_option(decay_rate, decay_warmup_batches)
        if decay_option is not None
        else None
    )
    if isinstance(
        bias_option, (AdditiveDynamicBiasConfig, MultiplicativeDynamicBiasConfig)
    ):
        return replace(
            bias_option,
            decay_config=bias_option.decay_config or decay_config,
            model_config=bias_option.model_config or model_config,
        )
    build_bias = bias_option
    if bias_option is MatrixBiasMixtureConfig:
        if generation is None and build_generation is not None:
            generation = build_generation()
        if generation is None:
            generation = MixtureGeneration()
        return MatrixBiasMixtureConfig(
            decay_config=decay_config,
            model_config=generation.router_model_config or model_config,
            num_experts=generation.num_experts,
        )
    elif bias_option is WeightedBankDynamicBiasConfig:
        build_bias = partial(
            WeightedBankDynamicBiasConfig, bank_expansion_factor=bank_expansion_factor
        )
    elif bias_option in (AdditiveDynamicBiasConfig, MultiplicativeDynamicBiasConfig):
        build_bias = partial(bias_option, gate_activation=ActivationOptions.DISABLED)
    return build_bias(decay_config=decay_config, model_config=model_config)


def build_diagonal_config(
    diagonal_option: type[DynamicDiagonalConfig] | None,
    *,
    model_config: LayerStackConfig | None = None,
    output_activation: ActivationOptions = ActivationOptions.DISABLED,
) -> DynamicDiagonalConfig | None:
    if diagonal_option is None:
        return None
    return diagonal_option(
        model_config=model_config, output_activation=output_activation
    )


def build_mask_config(
    options: MaskOptions,
    *,
    model_config: LayerStackConfig | None = None,
) -> AxisMaskConfig | None:
    option = options.row_mask_option
    if option is None:
        return None
    build_mask = axis_mask_constructor(option, options)
    return build_mask(
        mask_threshold=options.mask_threshold,
        mask_surrogate_scale=options.mask_surrogate_scale,
        mask_floor=options.mask_floor,
        model_config=model_config,
    )


def build_scoped_mask(
    option: type[AxisMaskConfig],
    options: ScopedMaskOptions,
    *,
    model_config: LayerStackConfig | None,
) -> AxisMaskConfig:
    build_mask = axis_mask_constructor(option, _ScopedDimensions(options))
    return build_mask(
        mask_threshold=options.threshold,
        mask_surrogate_scale=options.surrogate_scale,
        mask_floor=options.floor,
        model_config=model_config,
    )


class _BuildMask(Protocol):
    def __call__(
        self,
        *,
        mask_threshold: float,
        mask_surrogate_scale: float,
        mask_floor: float,
        model_config: LayerStackConfig | None,
    ) -> AxisMaskConfig: ...


def axis_mask_constructor(
    option: type[AxisMaskConfig],
    options: _MaskDimensions,
) -> _BuildMask:
    build_mask = option
    if option is TopSliceAxisMaskConfig:
        build_mask = partial(
            TopSliceAxisMaskConfig,
            mask_dimension_option=options.mask_dimension_option,
            mask_transition_width=options.mask_transition_width,
        )
    elif option is DiagonalAxisMaskConfig:
        build_mask = partial(
            DiagonalAxisMaskConfig, mask_transition_width=options.mask_transition_width
        )
    elif (
        option is PerAxisScoreMaskConfig or option is WeightInformedScoreAxisMaskConfig
    ):
        build_mask = partial(
            option, mask_dimension_option=options.mask_dimension_option
        )
    return build_mask


def _normalization_config(
    method: WeightNormalizationOptions | None,
    learnable_scale: bool,
    position: WeightNormalizationPositionOptions = WeightNormalizationPositionOptions.DISABLED,
) -> WeightNormalizationConfig | None:
    if method is None:
        return None
    return WeightNormalizationConfig(
        normalization_option=method,
        normalization_position_option=position,
        normalization_learnable_scale_flag=learnable_scale,
    )


_AdaptiveParameterConfigT = TypeVar("_AdaptiveParameterConfigT")


def resolve_enabled_adaptive_parameter_option(
    *,
    option_flag: bool,
    option: _AdaptiveParameterConfigT | None,
    option_flag_name: str,
    option_name: str,
) -> _AdaptiveParameterConfigT | None:
    if not option_flag:
        return None
    if option is None:
        raise ValueError(f"{option_name} must be set when {option_flag_name} is True.")
    return option
