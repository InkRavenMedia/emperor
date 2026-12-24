from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

from emperor.augmentations.adaptive_parameters import (
    DynamicWeightConfig,
    LowRankFactorSourceOptions,
)
from emperor.layers import (
    LayerStackConfig,
)
from models._adaptive_generation_options import GenerationSettingsReader
from models._adaptive_generation_options import generation_keys as generation_keys
from models._adaptive_generator_stack import (
    build_mixture_generation,
    build_weight_generation,
)
from models.vit._adaptive_options import (
    AdaptiveGeneratorStackSource,
    BiasGenerationOptions,
    WeightGenerationOptions,
)

if TYPE_CHECKING:
    from models.vit.expert_linear_adaptive._adaptive_generator_stack_config_factory import (
        AdaptiveGeneratorStackConfigFactory,
    )


@dataclass(frozen=True, slots=True)
class MixtureGenerationConfig:
    num_experts: int | None = None
    router_model_config: LayerStackConfig | None = None


@dataclass(frozen=True, slots=True)
class WeightGenerationConfig:
    factor_source: LowRankFactorSourceOptions | None = None
    input_factor_model_config: LayerStackConfig | None = None
    output_factor_model_config: LayerStackConfig | None = None
    coefficient_model_config: LayerStackConfig | None = None
    num_experts: int | None = None
    router_model_config: LayerStackConfig | None = None


class _GenerationSettings(
    GenerationSettingsReader[WeightGenerationOptions, BiasGenerationOptions]
):
    stack_source_type = AdaptiveGeneratorStackSource
    weight_options_type = WeightGenerationOptions
    bias_options_type = BiasGenerationOptions


def apply_generation_options(
    options: dict[str, Any], values: Mapping[str, Any], config_module: ModuleType
) -> dict[str, Any]:
    return _GenerationSettings.apply(options, values, config_module)


def build_weight_generation_config(
    options: WeightGenerationOptions,
    factory: AdaptiveGeneratorStackConfigFactory,
    weight_option: type[DynamicWeightConfig],
    weight_source: AdaptiveGeneratorStackSource | None = None,
) -> WeightGenerationConfig:
    return build_weight_generation(
        options,
        factory,
        weight_option,
        weight_source,
        weight_type=WeightGenerationConfig,
        default=WeightGenerationConfig,
    )


def build_mixture_generation_config(
    options: BiasGenerationOptions,
    factory: AdaptiveGeneratorStackConfigFactory,
) -> MixtureGenerationConfig:
    return build_mixture_generation(
        options, factory.build_config_from_source, MixtureGenerationConfig
    )
