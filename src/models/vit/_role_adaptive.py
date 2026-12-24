"""Adaptive projections for ViT halting predictors and residual queries."""

from dataclasses import dataclass
from operator import getitem
from types import ModuleType
from typing import Annotated, Any, cast, get_args

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdditiveDynamicBiasConfig,
    BroadcastSumDynamicWeightConfig,
    DiagonalAxisMaskConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    GroupingConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    PerAxisScoreMaskConfig,
    SoftWeightedBankDynamicWeightConfig,
    TopSliceAxisMaskConfig,
    WeightedBankDynamicBiasConfig,
    WeightInformedScoreAxisMaskConfig,
    WeightNormalizationOptions,
)
from emperor.layers import WeightedResidualConfig
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_augmentation import AdaptiveAugmentationFactory
from models._adaptive_linear_template import AdaptiveLinearLayerTemplateConfig
from models._cluster_controls import HaltingProjectionOptions
from models._flat_updates import pop_updates
from models._learned_grouping import GROUPING_FIELDS, grouping_from_overrides
from models._projection_model import ProjectionModelOptions
from models.vit import _residual_query_defaults as defaults
from models.vit._adaptive_options import (
    HIDDEN_ADAPTIVE_BIAS_FIELD_MAP,
    HIDDEN_ADAPTIVE_DIAGONAL_FIELD_MAP,
    HIDDEN_ADAPTIVE_MASK_FIELD_MAP,
    HIDDEN_ADAPTIVE_WEIGHT_FIELD_MAP,
    AdaptiveGeneratorStackConfigFactory,
    AdaptiveGeneratorStackOptions,
    AdaptiveGeneratorStackSource,
    BiasGenerationOptions,
    HiddenAdaptiveBiasOptions,
    HiddenAdaptiveDiagonalOptions,
    HiddenAdaptiveMaskOptions,
    HiddenAdaptiveWeightOptions,
    WeightGenerationOptions,
)

_FIELDS = {
    key.removeprefix("RESIDUAL_QUERY_").lower(): annotation
    for key, annotation in defaults.__annotations__.items()
    if key.startswith("RESIDUAL_QUERY_")
    and not key.startswith(("RESIDUAL_QUERY_MODEL_", "RESIDUAL_QUERY_STACK_"))
    and key.removeprefix("RESIDUAL_QUERY_").lower() not in GROUPING_FIELDS
}
_FACTOR_WEIGHTS = (
    OuterProductDynamicWeightConfig,
    BroadcastSumDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
)
_BANK_WEIGHTS = (
    LayeredWeightedBankDynamicWeightConfig,
    SoftWeightedBankDynamicWeightConfig,
)
_FAMILIES = {
    "weight_mixture_num_experts": ("weight_option", (MatrixWeightsMixtureConfig,)),
    "weight_factor_source": (
        "weight_option",
        (DiagonallyModulatedLowRankDynamicWeightConfig,),
    ),
    "generator_depth": (
        "weight_option",
        (*_FACTOR_WEIGHTS, *_BANK_WEIGHTS, HypernetworkDynamicWeightConfig),
    ),
    "weight_bank_expansion_factor": ("weight_option", _BANK_WEIGHTS),
    "weight_share_generator_flag": ("weight_option", _FACTOR_WEIGHTS),
    "weight_normalization_option": (
        "weight_option",
        (*_FACTOR_WEIGHTS, HypernetworkDynamicWeightConfig),
    ),
    "weight_normalization_position_option": (
        "weight_option",
        (OuterProductDynamicWeightConfig,),
    ),
    "bias_mixture_num_experts": ("bias_option", (MatrixBiasMixtureConfig,)),
    "bias_bank_expansion_factor": ("bias_option", (WeightedBankDynamicBiasConfig,)),
    "mask_transition_width": (
        "row_mask_option",
        (TopSliceAxisMaskConfig, DiagonalAxisMaskConfig),
    ),
    "mask_dimension_option": (
        "row_mask_option",
        (
            TopSliceAxisMaskConfig,
            PerAxisScoreMaskConfig,
            WeightInformedScoreAxisMaskConfig,
        ),
    ),
}


def _conditions(field: str) -> dict[str, tuple[Any, ...]]:
    conditions: dict[str, tuple[Any, ...]] = {}
    if not field.endswith("_option_flag") and not field.startswith(
        "adaptive_generator_stack_"
    ):
        owner = (
            "weight"
            if field == "generator_depth"
            else field.removeprefix("row_").split("_")[0]
        )
        conditions[f"{owner}_option_flag"] = (True,)
    if field in _FAMILIES:
        key, allowed = _FAMILIES[field]
        conditions[key] = allowed
    if field.startswith("bias_decay_"):
        conditions["bias_option"] = (AdditiveDynamicBiasConfig, MatrixBiasMixtureConfig)
    if field in (
        "weight_normalization_position_option",
        "weight_normalization_learnable_scale_flag",
    ):
        conditions["weight_normalization_option"] = tuple(WeightNormalizationOptions)
    return conditions


def declare_role_adaptive(namespace: dict[str, Any]) -> None:
    """Use one field vocabulary, keeping the original inner query's order."""
    applicability = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    for prefix, section in (
        (
            "RESIDUAL_QUERY_",
            Section(("Recurrent Attention Residual", "Query projection")),
        ),
        (
            "RECURRENT_HALTING_",
            Section(("Recurrent Layer Options", "Recurrent Halting Options")),
        ),
        ("CLUSTER_HALTING_", Section(("Neuron Cluster", "Halting"))),
        ("CLUSTER_RESIDUAL_QUERY_", Section(("Neuron Cluster", "Attention Residual"))),
    ):
        selector = (
            HaltingProjectionOptions
            if prefix == "CLUSTER_HALTING_"
            else ProjectionModelOptions
        )
        for field, annotation in _FIELDS.items():
            name = prefix + field.upper()
            if prefix != "RESIDUAL_QUERY_":
                kind, group = get_args(annotation)
                namespace[name] = getattr(defaults, "RESIDUAL_QUERY_" + field.upper())
                # No selected family means the existing route shortcut. The
                # UI must distinguish this from an explicit matrix mixture.
                if name == "CLUSTER_HALTING_WEIGHT_OPTION":
                    namespace[name] = None
                namespace["__annotations__"][name] = getitem(
                    cast(Any, Annotated), (kind, section.child(group.path[-1]))
                )
            applicability[name] = {
                prefix + "MODEL_OPTION": (selector.ADAPTIVE_LINEAR,),
                **{
                    prefix + key.upper(): values
                    for key, values in _conditions(field).items()
                },
            }


def pop_role_adaptive(
    prefix: str, values: dict[str, Any], config_module: ModuleType
) -> dict[str, Any]:
    fields = (*_FIELDS, *GROUPING_FIELDS) if prefix == "residual_query_" else _FIELDS
    return {
        key: values.pop(key)
        for field in fields
        if (key := prefix + field) in values and hasattr(config_module, key.upper())
    }


def _validate_fields(
    prefix: str, supplied: dict[str, Any], values: dict[str, Any]
) -> None:
    bias = values["bias_option"]
    for field in _FIELDS:
        key = prefix + field
        if supplied.get(key) is None or supplied[key] is False:
            continue
        for controller, allowed in _conditions(field).items():
            selected = values[controller]
            if selected not in allowed and type(selected) not in allowed:
                options = ", ".join(getattr(v, "__name__", str(v)) for v in allowed)
                raise ValueError(
                    f"{key} requires {prefix}{controller} set to {options}."
                )
        if isinstance(
            bias, (AdditiveDynamicBiasConfig, MultiplicativeDynamicBiasConfig)
        ):
            if (
                field.startswith("bias_generator_stack_")
                and bias.model_config is not None
            ):
                raise ValueError(
                    f"{key} conflicts with {prefix}bias_option.model_config."
                )
            if field.startswith("bias_decay_") and bias.decay_config is not None:
                raise ValueError(
                    f"{key} conflicts with {prefix}bias_option.decay_config."
                )
        if field in (
            "weight_generator_stack_hidden_dim",
            "bias_generator_stack_hidden_dim",
        ):
            layers = field.removesuffix("hidden_dim") + "num_layers"
            depth = values[layers]
            if depth is None:
                depth = values["adaptive_generator_stack_num_layers"]
            if depth == 1:
                raise ValueError(
                    f"{key} requires at least two layers in {prefix}{layers}."
                )
        if field.endswith("mixture_num_experts") and values[field] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
        if field.endswith(("_decay_rate", "_decay_warmup_batches")):
            owner = field.split("_")[0]
            if values[field] and values[f"{owner}_decay_option"] is None:
                raise ValueError(f"{key} requires {prefix}{owner}_decay_option.")


@dataclass(frozen=True)
class ResidualQueryAdaptiveOptions:
    generator: AdaptiveGeneratorStackOptions
    weight: HiddenAdaptiveWeightOptions
    bias: HiddenAdaptiveBiasOptions
    diagonal: HiddenAdaptiveDiagonalOptions
    mask: HiddenAdaptiveMaskOptions
    grouping: GroupingConfig | None

    def __post_init__(self) -> None:
        if not any(
            option.option_flag
            for option in (self.weight, self.bias, self.diagonal, self.mask)
        ):
            raise ValueError(
                "ADAPTIVE_LINEAR requires at least one adaptive parameter."
            )

    def projection(self, *, bias_flag: bool | None) -> AdaptiveLinearLayerConfig:
        if self.bias.option_flag and not bias_flag:
            raise ValueError(
                "An adaptive bias requires the projection stack bias_flag."
            )
        factory = AdaptiveAugmentationFactory(
            AdaptiveGeneratorStackConfigFactory(self.generator)
        )
        augmentation = factory.build(
            weight=self.weight,
            bias=self.bias,
            diagonal=self.diagonal,
            mask=self.mask,
            grouping=self.grouping,
        )
        return AdaptiveLinearLayerTemplateConfig(
            bias_flag=bias_flag, adaptive_augmentation_config=augmentation
        )


def _source(values: dict[str, Any], role: str) -> AdaptiveGeneratorStackSource:
    width = values.get(f"{role}_generator_stack_hidden_dim")
    depth = values.get(f"{role}_generator_stack_num_layers")
    return AdaptiveGeneratorStackSource(
        independent_flag=width is not None or depth is not None,
        hidden_dim=width,
        layer_norm_position=None,
        num_layers=depth,
        activation=None,
        residual_connection_option=None,
        dropout_probability=None,
        last_layer_bias_option=None,
        apply_output_postprocessing_flag=None,
        bias_flag=None,
    )


def adaptive_options(
    prefix: str, overrides: dict[str, Any], config_module: ModuleType
) -> ResidualQueryAdaptiveOptions:
    values = {
        field: overrides.get(
            prefix + field, getattr(config_module, (prefix + field).upper())
        )
        for field in _FIELDS
    }
    _validate_fields(prefix, overrides, values)
    weighted = values.pop("adaptive_generator_stack_weighted_residual_flag")
    generator = AdaptiveGeneratorStackOptions(
        residual_connection_option=WeightedResidualConfig if weighted else None,
        **{
            key.removeprefix("adaptive_generator_stack_"): value
            for key, value in values.items()
            if key.startswith("adaptive_generator_stack_")
        },
    )
    return ResidualQueryAdaptiveOptions(
        generator=generator,
        grouping=grouping_from_overrides(overrides, config_module, prefix)
        if prefix == "residual_query_"
        else None,
        weight=HiddenAdaptiveWeightOptions(
            generator_stack_source=_source(values, "weight"),
            generation=WeightGenerationOptions(
                factor_source=values["weight_factor_source"],
                mixture_num_experts=values["weight_mixture_num_experts"],
            ),
            **pop_updates(values, HIDDEN_ADAPTIVE_WEIGHT_FIELD_MAP),
        ),
        bias=HiddenAdaptiveBiasOptions(
            generator_stack_source=_source(values, "bias"),
            generation=BiasGenerationOptions(
                mixture_num_experts=values["bias_mixture_num_experts"],
            ),
            **pop_updates(values, HIDDEN_ADAPTIVE_BIAS_FIELD_MAP),
        ),
        diagonal=HiddenAdaptiveDiagonalOptions(
            generator_stack_source=_source(values, "diagonal"),
            **pop_updates(values, HIDDEN_ADAPTIVE_DIAGONAL_FIELD_MAP),
        ),
        mask=HiddenAdaptiveMaskOptions(
            generator_stack_source=_source(values, "mask"),
            **pop_updates(values, HIDDEN_ADAPTIVE_MASK_FIELD_MAP),
        ),
    )


def adaptive_projection(
    prefix: str, values: dict[str, Any], config_module: ModuleType, *, bias_flag: bool
) -> AdaptiveLinearLayerConfig:
    return adaptive_options(prefix, values, config_module).projection(
        bias_flag=bias_flag
    )
