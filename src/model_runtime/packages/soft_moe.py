"""Shared CLI defaults and binding for package-declared Soft MoE components."""

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, fields
from math import isfinite
from types import ModuleType
from typing import Any, get_type_hints

from emperor.attention import SoftMixtureAttentionConfig, SparseTopKAttentionConfig
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.layers import (
    ActivationOptions,
    AttentionResidualConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    ResidualConfig,
    WeightedBlendResidualConfig,
    WeightedResidualConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.sampler import RouterConfig


# Dimension and layer-model fields are supplied by the mixture owner. Routers
# must emit raw logits; noisy top-k and context controllers are not Soft MoE options.
@dataclass(frozen=True, slots=True)
class _ScoringSettings:
    num_experts: int | None = None
    slots_per_expert: int = 2
    scoring_hidden_dim: int = 32
    scoring_num_layers: int = 2
    scoring_activation: ActivationOptions = ActivationOptions.RELU
    scoring_dropout_probability: float = 0.0
    scoring_layer_norm_position: LayerNormPositionOptions = (
        LayerNormPositionOptions.DISABLED
    )
    scoring_normalization: NormalizationOptions = NormalizationOptions.RMS_NORM
    scoring_last_layer_bias_option: LastLayerBiasOptions = LastLayerBiasOptions.DEFAULT
    scoring_residual_connection_option: type[ResidualConfig] | None = None
    scoring_residual_model_flag: bool = False


@dataclass(frozen=True, slots=True)
class _CoefficientSettings:
    hidden_dim: int
    num_layers: int
    last_layer_bias_option: LastLayerBiasOptions
    apply_output_postprocessing_flag: bool
    activation: ActivationOptions
    layer_norm_position: LayerNormPositionOptions
    normalization: NormalizationOptions
    residual_connection_option: type[ResidualConfig] | None
    residual_block_size: int | None
    residual_rms_norm_epsilon: float | None
    dropout_probability: float
    bias_flag: bool


_SCORING_TYPES = get_type_hints(_ScoringSettings)
_DEFAULTS: dict[str, tuple[Any, Any]] = {
    option.name: (_SCORING_TYPES[option.name], option.default)
    for option in fields(_ScoringSettings)
}
_POSITIVE_FIELDS = (
    "num_experts",
    "slots_per_expert",
    "scoring_hidden_dim",
    "scoring_num_layers",
)


def soft_moe_scoring_supports_residual(key: str | None, candidate: type) -> bool:
    """Scoring stacks emit raw logits, which cannot run depth attention."""
    is_scoring_selector = key is not None and key.endswith(
        "SOFT_MOE_SCORING_RESIDUAL_CONNECTION_OPTION"
    )
    return not is_scoring_selector or not issubclass(candidate, AttentionResidualConfig)


def _component_prefixes(namespace: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        key.removesuffix("_CONFIG").lower()
        for key in namespace
        if key == "SOFT_MOE_CONFIG" or key.endswith("_SOFT_MOE_CONFIG")
    )


def _selector_key(prefix: str) -> str:
    if prefix == "attention_soft_moe":
        return "attention_option"
    return prefix.removesuffix("soft_moe") + "expert_option"


def declare_soft_moe_runtime_defaults(namespace: MutableMapping[str, Any]) -> None:
    """Expose typed component choices and role-specific scoring parameters.

    Packages with token mixtures already own the main EXPERT_OPTION. Other
    components can opt into a slot mixture by selecting its configuration type.
    Scoring settings inherit from the shared controls. Selection is local.
    """
    prefixes = _component_prefixes(namespace)
    if not prefixes:
        return
    annotations = namespace.setdefault("__annotations__", {})
    aliases = namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})
    hidden_keys = namespace.get("CONFIG_SCHEMA_SKIP_KEYS", set())
    for prefix in dict.fromkeys(("soft_moe", *prefixes)):
        owner_key = f"{prefix.upper()}_CONFIG"
        if owner_key not in namespace:
            owner_key = f"{prefixes[0].upper()}_CONFIG"
        selector = _selector_key(prefix).upper()
        if prefix in prefixes and selector not in namespace:
            namespace[selector] = None
            annotations[selector] = type[SoftMixtureOfExpertsConfig] | None
            aliases[selector] = owner_key
        hidden_keys.discard(selector)
        for suffix, (annotation, default) in _DEFAULTS.items():
            key = f"{prefix}_{suffix}".upper()
            if prefix != "soft_moe":
                annotation = annotation | None
                default = None
            namespace.setdefault(key, default)
            annotations.setdefault(key, annotation)
            aliases[key] = owner_key
            hidden_keys.discard(key)

    if "attention_soft_moe" in prefixes:
        applicable = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
        for key in namespace:
            if key in hidden_keys:
                continue
            if key.startswith("ATTENTION_SOFT_MOE_"):
                applicable[key] = {"ATTENTION_OPTION": (SoftMixtureAttentionConfig,)}
            if key == "EXPERT_ATTENTION_USE_KV_EXPERT_MODELS_FLAG":
                applicable[key] = {"ATTENTION_OPTION": (SparseTopKAttentionConfig,)}


def validate_soft_moe_runtime_values(
    values: Mapping[str, Any], config_module: ModuleType
) -> None:
    """Reject invalid scalar controls even when the corresponding branch is off."""
    prefixes = _component_prefixes(vars(config_module))
    if not prefixes:
        return
    for prefix in dict.fromkeys(("soft_moe", *prefixes)):
        for suffix in _POSITIVE_FIELDS:
            key = f"{prefix}_{suffix}"
            value = values.get(key)
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError(f"{key} must be positive; got {value!r}")
        dropout_key = f"{prefix}_scoring_dropout_probability"
        dropout = values.get(dropout_key)
        if dropout is not None and not 0 <= dropout <= 1:
            raise ValueError(f"{dropout_key} must be between 0 and 1")


def _setting(
    values: Mapping[str, Any], config_module: ModuleType, prefix: str, suffix: str
) -> Any:
    """Apply an explicit role setting, then the shared Soft MoE setting."""
    keys = tuple(dict.fromkeys((f"{prefix}_{suffix}", f"soft_moe_{suffix}")))
    for key in keys:
        if key in values and values[key] is not None:
            return values[key]
    for key in keys:
        default = getattr(config_module, key.upper(), None)
        if default is not None:
            return default
    return _DEFAULTS[suffix][1]


def _existing_config(
    values: Mapping[str, Any], config_module: ModuleType, prefix: str
) -> SoftMixtureOfExpertsConfig | None:
    key = f"{prefix}_config"
    if key in values:
        return values[key]
    options_key = "feed_forward_options"
    if prefix == "attention_soft_moe":
        options_key = "attention_options"
    options = values.get(options_key)
    return getattr(options, key, getattr(config_module, key.upper(), None))


def _build_config(
    values: Mapping[str, Any], config_module: ModuleType, prefix: str
) -> SoftMixtureOfExpertsConfig:
    settings = _ScoringSettings(
        **{
            option.name: _setting(values, config_module, prefix, option.name)
            for option in fields(_ScoringSettings)
        }
    )
    num_experts = settings.num_experts
    if num_experts is None:
        mixture_options = values.get("mixture_options")
        default_experts = getattr(config_module, "NUM_EXPERTS", 4)
        num_experts = values.get(
            "num_experts", getattr(mixture_options, "num_experts", default_experts)
        )
    residual_config = _scoring_residual(settings, values, config_module, prefix)
    layer_config = LayerConfig(
        activation=settings.scoring_activation,
        dropout_probability=settings.scoring_dropout_probability,
        layer_norm_position=settings.scoring_layer_norm_position,
        normalization=settings.scoring_normalization,
        residual_config=residual_config,
        layer_model_config=None,
    )
    scoring_stack = LayerStackConfig(
        hidden_dim=settings.scoring_hidden_dim,
        num_layers=settings.scoring_num_layers,
        last_layer_bias_option=settings.scoring_last_layer_bias_option,
        apply_output_postprocessing_flag=False,
        layer_config=layer_config,
    )
    router_config = RouterConfig(noisy_topk_flag=False, model_config=scoring_stack)
    return SoftMixtureOfExpertsConfig(
        num_experts=num_experts,
        slots_per_expert=settings.slots_per_expert,
        router_config=router_config,
    )


def _scoring_residual(
    settings: _ScoringSettings,
    values: Mapping[str, Any],
    config_module: ModuleType,
    prefix: str,
) -> ResidualConfig | None:
    residual_config = None
    residual_option = settings.scoring_residual_connection_option
    residual_model_flag = settings.scoring_residual_model_flag
    if residual_model_flag and (
        not isinstance(residual_option, type)
        or not issubclass(
            residual_option, (WeightedResidualConfig, WeightedBlendResidualConfig)
        )
    ):
        raise ValueError(
            f"{prefix.upper()}_SCORING_RESIDUAL_MODEL_FLAG=True requires "
            f"{prefix.upper()}_SCORING_RESIDUAL_CONNECTION_OPTION to select "
            "WeightedResidualConfig or WeightedBlendResidualConfig."
        )
    if residual_option is not None:
        if not soft_moe_scoring_supports_residual(
            f"{prefix.upper()}_SCORING_RESIDUAL_CONNECTION_OPTION", residual_option
        ):
            raise ValueError(
                "Soft MoE scoring cannot use AttentionResidualConfig: it requires "
                "output postprocessing, but the router requires raw logits."
            )
        if issubclass(
            residual_option, (WeightedResidualConfig, WeightedBlendResidualConfig)
        ):
            residual_config = residual_option(
                coefficient_activation=values.get(
                    "residual_coefficient_activation",
                    getattr(
                        config_module,
                        "RESIDUAL_COEFFICIENT_ACTIVATION",
                        ActivationOptions.SIGMOID,
                    ),
                ),
                model_config=(
                    _build_coefficient_stack(values, config_module)
                    if residual_model_flag
                    else None
                ),
            )
        else:
            residual_config = residual_option()
    return residual_config


def _residual_stack_setting(
    values: Mapping[str, Any], config_module: ModuleType, field: str
) -> Any:
    """Apply residual-stack overrides to the shared submodule-stack settings."""
    independent = values.get(
        "residual_stack_independent_flag", config_module.RESIDUAL_STACK_INDEPENDENT_FLAG
    )
    residual_key = f"residual_stack_{field}"
    override = values.get(residual_key, getattr(config_module, residual_key.upper()))
    if (
        independent or field in {"residual_block_size", "residual_rms_norm_epsilon"}
    ) and override is not None:
        return override
    submodule_key = f"submodule_stack_{field}"
    if submodule_key in values:
        return values[submodule_key]
    submodule_options = values.get("submodule_stack_options")
    if submodule_options is not None:
        return getattr(submodule_options, field)
    return getattr(config_module, submodule_key.upper())


def _build_coefficient_stack(
    values: Mapping[str, Any], config_module: ModuleType
) -> LayerStackConfig:
    """Build the scoring residual's coefficient model from Residual Stack Options."""
    if values.get(
        "residual_stack_residual_model_flag",
        config_module.RESIDUAL_STACK_RESIDUAL_MODEL_FLAG,
    ):
        raise ValueError(
            "RESIDUAL_STACK_RESIDUAL_MODEL_FLAG=True would recursively define "
            "the residual coefficient stack in itself."
        )
    settings = _CoefficientSettings(
        **{
            option.name: _residual_stack_setting(values, config_module, option.name)
            for option in fields(_CoefficientSettings)
        }
    )
    residual_config = None
    residual_option = settings.residual_connection_option
    if residual_option is not None:
        if issubclass(
            residual_option, (WeightedResidualConfig, WeightedBlendResidualConfig)
        ):
            residual_config = residual_option(
                coefficient_activation=values.get(
                    "residual_coefficient_activation",
                    config_module.RESIDUAL_COEFFICIENT_ACTIVATION,
                )
            )
        elif issubclass(residual_option, AttentionResidualConfig):
            residual_config = residual_option(
                block_size=settings.residual_block_size,
                rms_norm_epsilon=settings.residual_rms_norm_epsilon,
            )
        else:
            residual_config = residual_option()
    return LayerStackConfig(
        hidden_dim=settings.hidden_dim,
        num_layers=settings.num_layers,
        last_layer_bias_option=settings.last_layer_bias_option,
        apply_output_postprocessing_flag=settings.apply_output_postprocessing_flag,
        layer_config=LayerConfig(
            activation=settings.activation,
            layer_norm_position=settings.layer_norm_position,
            normalization=settings.normalization,
            residual_config=residual_config,
            dropout_probability=settings.dropout_probability,
            layer_model_config=LinearLayerConfig(bias_flag=settings.bias_flag),
        ),
    )


def _bind_attention_router(
    values: Mapping[str, Any],
    config_module: ModuleType,
    resolved: dict[str, Any],
) -> None:
    """A custom router config supplies settings for the selected attention algorithm."""
    options = values.get("attention_options")
    selection = values.get(
        "attention_option",
        getattr(options, "attention_option", config_module.ATTENTION_OPTION),
    )
    if selection is not SparseTopKAttentionConfig and values.get(
        "expert_attention_use_kv_expert_models_flag"
    ):
        raise ValueError(
            "Only SparseTopKAttentionConfig supports expert key/value projections."
        )
    template = _existing_config(values, config_module, "attention_soft_moe")
    overrides = [
        key
        for key, value in values.items()
        if key.startswith("attention_soft_moe_")
        and key != "attention_soft_moe_config"
        and value is not None
    ]
    if selection is not SoftMixtureAttentionConfig:
        if overrides or template is not None:
            controls = ", ".join(overrides) or "attention_soft_moe_config"
            raise ValueError(
                f"{controls} requires attention_option=SoftMixtureAttentionConfig."
            )
        return
    if template is None:
        resolved["attention_soft_moe_config"] = _build_config(
            values, config_module, "attention_soft_moe"
        )
    elif overrides:
        raise ValueError(
            f"{', '.join(overrides)} conflicts with attention_soft_moe_config."
        )


def resolve_soft_moe_runtime_defaults(
    values: Mapping[str, Any], config_module: ModuleType
) -> dict[str, Any]:
    """Bind scalar controls to the typed fields consumed by every model builder."""
    resolved = dict(values)
    prefixes = _component_prefixes(vars(config_module))
    if not prefixes:
        return resolved
    for prefix in prefixes:
        if prefix == "attention_soft_moe":
            _bind_attention_router(values, config_module, resolved)
            continue
        selector = _selector_key(prefix)
        default = getattr(config_module, selector.upper())
        selected = values.get(selector, default)
        template = _existing_config(values, config_module, prefix)
        if template is not None:
            if selector in values and selected is not SoftMixtureOfExpertsConfig:
                raise ValueError(
                    f"{selector} conflicts with {prefix}_config. Select "
                    "SoftMixtureOfExpertsConfig or omit the template."
                )
            # A typed template is itself an explicit choice for this role.
            if default is not None:
                resolved[selector] = SoftMixtureOfExpertsConfig
        elif selected is SoftMixtureOfExpertsConfig:
            resolved[f"{prefix}_config"] = _build_config(values, config_module, prefix)
        # Optional choices exist solely to materialize their component template.
        # Token packages consume the required selector as part of mixture_options.
        if default is None:
            resolved.pop(selector, None)
    for prefix in dict.fromkeys(("soft_moe", *prefixes)):
        for suffix in _DEFAULTS:
            resolved.pop(f"{prefix}_{suffix}", None)
    return resolved
