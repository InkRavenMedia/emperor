"""Router, sampler, halting, and growth options shared by model clusters."""

from collections.abc import Mapping
from dataclasses import fields, replace
from operator import getitem
from types import SimpleNamespace
from typing import Annotated, Any, cast

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    GeneratorDynamicBiasConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.config import ConfigBase
from emperor.halting import (
    HaltingConfig,
    HaltingHiddenStateModeOptions,
    SoftHaltingConfig,
    StickBreakingConfig,
)
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    AttentionResidualConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    MirroredLayerStackConfig,
    NormalizationOptions,
    ResidualConfig,
    WeightedBlendResidualConfig,
    WeightedResidualConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    NeuronClusterConfig,
    TerminalRoutingTreeConfig,
    TerminalRoutingTreeDepthOptions,
)
from emperor.sampler import RouterConfig, SamplerConfig
from model_runtime.packages.configuration_metadata import Section
from models._residual_stack import ResidualStackSettings, build_residual_config

_STACK_OPTIONS = {
    "HIDDEN_DIM": int | None,
    "NUM_LAYERS": int | None,
    "ACTIVATION": ActivationOptions | None,
    "LAYER_NORM_POSITION": LayerNormPositionOptions | None,
    "NORMALIZATION": NormalizationOptions | None,
    "RESIDUAL_CONNECTION_OPTION": type[ResidualConfig] | None,
    "RESIDUAL_MODEL_FLAG": bool | None,
    "RESIDUAL_BLOCK_SIZE": int | None,
    "RESIDUAL_RMS_NORM_EPSILON": float | None,
    "DROPOUT_PROBABILITY": float | None,
    "LAST_LAYER_BIAS_OPTION": LastLayerBiasOptions | None,
    "APPLY_OUTPUT_POSTPROCESSING_FLAG": bool | None,
    "BIAS_FLAG": bool | None,
}

_CAPACITY_OPTIONS = {
    "CLUSTER_BEAM_WIDTH": (int | None, None),
    "CLUSTER_GROWTH_COOLDOWN_STEPS": (int | None, None),
    "CLUSTER_MAX_TOTAL_GROWTHS": (int | None, None),
    "CLUSTER_ESCAPE_DRIVEN_GROWTH_FLAG": (bool, False),
    "CLUSTER_MITOSIS_INITIALIZATION_FLAG": (bool, False),
}
_TREE_OPTIONS = {
    "CLUSTER_TERMINAL_ROUTING_TREE_DEPTH": (
        TerminalRoutingTreeDepthOptions | None,
        None,
    ),
    "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_1_BRANCH_COUNT": (int | None, None),
    "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_1_TOP_K": (int | None, None),
    "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_2_BRANCH_COUNT": (int | None, None),
    "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_2_TOP_K": (int | None, None),
}
_ROUTER_OPTIONS = {
    "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG": (ConfigBase | None, None),
    **{
        f"CLUSTER_TERMINAL_ROUTER_{name}": (kind, None)
        for name, kind in _STACK_OPTIONS.items()
    },
}
_ENTRY_OPTIONS = {"CLUSTER_ENTRY_ROUTER_MODEL_CONFIG": (ConfigBase | None, None)}
_SAMPLER_OPTIONS = {
    "CLUSTER_TERMINAL_SAMPLER_THRESHOLD": (float, 0.0),
    "CLUSTER_TERMINAL_SAMPLER_FILTER_ABOVE_THRESHOLD": (bool, False),
    "CLUSTER_TERMINAL_SAMPLER_NUM_TOPK_SAMPLES": (int, 0),
    "CLUSTER_TERMINAL_SAMPLER_NORMALIZE_PROBABILITIES_FLAG": (bool | None, None),
    "CLUSTER_TERMINAL_SAMPLER_NOISY_TOPK_FLAG": (bool, False),
    "CLUSTER_TERMINAL_SAMPLER_COEFFICIENT_OF_VARIATION_LOSS_WEIGHT": (float, 0.0),
    "CLUSTER_TERMINAL_SAMPLER_SWITCH_LOSS_WEIGHT": (float, 0.0),
    "CLUSTER_TERMINAL_SAMPLER_ZERO_CENTRED_LOSS_WEIGHT": (float, 0.0),
    "CLUSTER_TERMINAL_SAMPLER_MUTUAL_INFORMATION_LOSS_WEIGHT": (float, 0.0),
}
_HALTING_OPTIONS = {
    "CLUSTER_HALTING_OPTION": (type[HaltingConfig], StickBreakingConfig),
    "CLUSTER_HALTING_DROPOUT": (float, 0.0),
    "CLUSTER_HALTING_HIDDEN_STATE_MODE": (
        HaltingHiddenStateModeOptions,
        HaltingHiddenStateModeOptions.RAW,
    ),
    "CLUSTER_HALTING_OUTPUT_DIM": (int, 2),
    **{
        f"CLUSTER_HALTING_STACK_{name}": (kind, None)
        for name, kind in _STACK_OPTIONS.items()
    },
}
_OPTIONS_BY_SECTION = (
    (None, _CAPACITY_OPTIONS),
    ("Routing Tree", _TREE_OPTIONS),
    ("Terminal Router", _ROUTER_OPTIONS),
    ("Entry Router", _ENTRY_OPTIONS),
    ("Terminal Sampler", _SAMPLER_OPTIONS),
    ("Halting", _HALTING_OPTIONS),
)
ADVANCED_CLUSTER_DEFAULTS = {
    key: default
    for _, options in _OPTIONS_BY_SECTION
    for key, (_, default) in options.items()
}


def declare_advanced_cluster_defaults(
    namespace: dict[str, Any], section: Section
) -> None:
    annotations = namespace["__annotations__"]
    for title, options in _OPTIONS_BY_SECTION:
        group = section if title is None else section.child(title)
        for key, (kind, value) in options.items():
            if key not in namespace:
                namespace[key] = value
                annotations[key] = getitem(cast(Any, Annotated), (kind, group))
    for option in (
        AdditiveResidualConfig,
        AttentionResidualConfig,
        SoftHaltingConfig,
        StickBreakingConfig,
        WeightedBlendResidualConfig,
        WeightedResidualConfig,
    ):
        namespace.setdefault(option.__name__, option)

    router_types = {
        kind.__name__: kind
        for kind in (
            ActivationOptions,
            AdaptiveLinearLayerConfig,
            AdaptiveParameterAugmentationConfig,
            GeneratorDynamicBiasConfig,
            LastLayerBiasOptions,
            LayerConfig,
            LayerNormPositionOptions,
            LayerStackConfig,
            LinearLayerConfig,
            MatrixWeightsMixtureConfig,
            MirroredLayerStackConfig,
            NormalizationOptions,
        )
    }
    object_types = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
    object_types.setdefault("CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG", router_types)
    object_types.setdefault("CLUSTER_ENTRY_ROUTER_MODEL_CONFIG", router_types)


def _routing_tree(options: Mapping[str, Any]) -> TerminalRoutingTreeConfig | None:
    depth = options.get("CLUSTER_TERMINAL_ROUTING_TREE_DEPTH")
    levels = tuple(
        options.get(f"CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_{level}_{setting}")
        for level in (1, 2)
        for setting in ("BRANCH_COUNT", "TOP_K")
    )
    if depth is None:
        if any(value is not None for value in levels):
            raise ValueError(
                "Set cluster_terminal_routing_tree_depth with tree level options."
            )
        return None

    required = (depth.value - 1) * 2
    if any(type(value) is not int or value <= 0 for value in levels[:required]):
        raise ValueError(
            f"Routing tree depth {depth.value} requires positive branch and top-k "
            f"counts for each of its {depth.value - 1} direction levels."
        )
    if any(value is not None for value in levels[required:]):
        raise ValueError(
            f"Too many direction levels for routing tree depth {depth.value}."
        )
    return TerminalRoutingTreeConfig(
        depth=depth,
        direction_branch_counts=levels[:required:2],
        direction_top_k=levels[1:required:2],
    )


def _residual_stack(
    config: LayerStackConfig, layer: LayerConfig
) -> ResidualStackSettings:
    return cast(
        ResidualStackSettings,
        SimpleNamespace(
            coefficient_activation=ActivationOptions.SIGMOID,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            last_layer_bias_option=config.last_layer_bias_option,
            apply_output_postprocessing_flag=config.apply_output_postprocessing_flag,
            activation=layer.activation,
            layer_norm_position=layer.layer_norm_position,
            normalization=layer.normalization,
            dropout_probability=layer.dropout_probability,
            bias_flag=getattr(layer.layer_model_config, "bias_flag", True),
            residual_connection_option=None,
            residual_model_flag=False,
            residual_block_size=None,
            residual_rms_norm_epsilon=None,
        ),
    )


def _configure_stack(
    config: ConfigBase, prefix: str, options: Mapping[str, Any]
) -> ConfigBase:
    overrides = {
        key.lower(): options[f"{prefix}{key}"]
        for key in _STACK_OPTIONS
        if options.get(f"{prefix}{key}") is not None
    }
    if not overrides:
        return config
    if not isinstance(config, LayerStackConfig) or config.layer_config is None:
        raise ValueError(f"{prefix.lower()} stack options require a LayerStackConfig.")
    layer = config.layer_config
    stack_keys = {field.name for field in fields(LayerStackConfig)}
    stack_overrides = {
        key: value for key, value in overrides.items() if key in stack_keys
    }
    layer_keys = {
        "activation",
        "layer_norm_position",
        "normalization",
        "dropout_probability",
    }
    layer = replace(
        layer, **{key: value for key, value in overrides.items() if key in layer_keys}
    )
    if "bias_flag" in overrides:
        if not isinstance(layer.layer_model_config, LinearLayerConfig):
            raise ValueError(f"{prefix.lower()}bias_flag requires a linear projection.")
        layer = replace(
            layer,
            layer_model_config=replace(
                layer.layer_model_config, bias_flag=overrides["bias_flag"]
            ),
        )
    if any(key.startswith("residual_") for key in overrides):
        layer = replace(
            layer,
            residual_config=build_residual_config(
                overrides.get("residual_connection_option"),
                overrides.get("residual_model_flag", False),
                _residual_stack(replace(config, **stack_overrides), layer),
                residual_block_size=overrides.get("residual_block_size"),
                residual_rms_norm_epsilon=overrides.get("residual_rms_norm_epsilon"),
                selector_field=f"{prefix.lower()}residual_connection_option",
                model_flag_field=f"{prefix.lower()}residual_model_flag",
            ),
        )
    return replace(config, layer_config=layer, **stack_overrides)


def _terminal_sampler(
    sampler: SamplerConfig, options: Mapping[str, Any]
) -> SamplerConfig:
    sampler_overrides = {
        key.removeprefix("CLUSTER_TERMINAL_SAMPLER_").lower(): options[key]
        for key in _SAMPLER_OPTIONS
        if options.get(key) is not None
    }
    if "num_topk_samples" in sampler_overrides:
        sampler_overrides["num_topk_samples"] = min(
            sampler_overrides["num_topk_samples"], sampler.top_k
        )
    router = sampler.router_config
    custom = options.get("CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG")
    if custom is not None:
        # A full model configuration takes priority over the cluster's default scorer.
        model_config = custom
    else:
        model_config = router.model_config
    model_config = _configure_stack(model_config, "CLUSTER_TERMINAL_ROUTER_", options)
    router = replace(
        router,
        model_config=model_config,
        noisy_topk_flag=sampler_overrides.get(
            "noisy_topk_flag", router.noisy_topk_flag
        ),
    )
    return replace(sampler, router_config=router, **sampler_overrides)


def _entry_sampler(
    cluster: NeuronClusterConfig, width: int, config: ConfigBase
) -> SamplerConfig:
    x = cluster.initial_x_axis_total_neurons or cluster.x_axis_total_neurons
    y = cluster.initial_y_axis_total_neurons or cluster.y_axis_total_neurons
    outputs = x * y
    sampler = (
        cluster.entry_sampler_config
        or cluster.neuron_config.terminal_config.sampler_config
    )
    return replace(
        sampler,
        num_experts=outputs,
        top_k=min(sampler.top_k, outputs),
        num_topk_samples=min(sampler.num_topk_samples, sampler.top_k, outputs),
        router_config=RouterConfig(
            input_dim=width,
            num_experts=outputs,
            noisy_topk_flag=sampler.noisy_topk_flag,
            model_config=config,
        ),
    )


def _halting_config(config: HaltingConfig, options: Mapping[str, Any]) -> HaltingConfig:
    gate = _configure_stack(
        config.halting_gate_config, "CLUSTER_HALTING_STACK_", options
    )
    if "CLUSTER_HALTING_OUTPUT_DIM" in options:
        gate = replace(gate, output_dim=options["CLUSTER_HALTING_OUTPUT_DIM"])
    option = options.get("CLUSTER_HALTING_OPTION", type(config))
    return option(
        input_dim=config.input_dim,
        threshold=config.threshold,
        dropout_probability=options.get(
            "CLUSTER_HALTING_DROPOUT", config.dropout_probability
        ),
        hidden_state_mode=options.get(
            "CLUSTER_HALTING_HIDDEN_STATE_MODE", config.hidden_state_mode
        ),
        halting_gate_config=gate,
        ponder_cost_weight=config.ponder_cost_weight,
        min_steps=config.min_steps,
    )


def apply_advanced_cluster_controls(
    cluster: NeuronClusterConfig, width: int, options: Mapping[str, Any]
) -> NeuronClusterConfig:
    """Apply explicit advanced overrides, keeping the model supplied by the caller."""
    updates = {
        key.removeprefix("CLUSTER_").lower(): options[key]
        for key in _CAPACITY_OPTIONS
        if key in options
    }
    neuron = cluster.neuron_config
    terminal = neuron.terminal_config
    sampler = _terminal_sampler(terminal.sampler_config, options)
    tree = (
        _routing_tree(options)
        if _TREE_OPTIONS.keys() & options.keys()
        else terminal.routing_tree_config
    )
    NeuronClusterConfig.validate_routing_balance_loss_weight(
        cluster.routing_balance_loss_weight,
        cluster.sequence_routing_mode,
        has_routing_tree=tree is not None,
    )
    terminal = replace(terminal, sampler_config=sampler, routing_tree_config=tree)
    updates["neuron_config"] = replace(neuron, terminal_config=terminal)
    if (entry := options.get("CLUSTER_ENTRY_ROUTER_MODEL_CONFIG")) is not None:
        updates["entry_sampler_config"] = _entry_sampler(cluster, width, entry)
    if cluster.halting_config is not None:
        updates["halting_config"] = _halting_config(cluster.halting_config, options)
    return replace(cluster, **updates)
