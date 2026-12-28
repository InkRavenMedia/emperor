from collections.abc import Mapping
from dataclasses import fields, replace
from enum import Enum
from operator import getitem
from types import SimpleNamespace
from typing import Annotated, Any, cast

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    OuterProductDynamicWeightConfig,
)
from emperor.config import ConfigBase
from emperor.halting import (
    AdaptiveComputationTimeConfig,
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
    NormalizationOptions,
    RecurrentCompositionConfig,
    ResidualConfig,
    WeightedBlendResidualConfig,
    WeightedResidualConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    NeuronClusterConfig,
    NeuronSequenceRoutingOptions,
    TerminalRoutingTreeConfig,
    TerminalRoutingTreeDepthOptions,
    WeightedReadinessVoteConfig,
)
from emperor.sampler import (
    BranchRouterConfig,
    CentroidRouterConfig,
    DecayBalanceConfig,
    ExactBalanceConfig,
    GatedBalanceConfig,
    HistogramBalanceConfig,
    IntegralBalanceConfig,
    PriceSelectionConfig,
    RouterConfig,
    SamplerConfig,
    SignBalanceConfig,
    SinkhornSelectionConfig,
)
from model_runtime.packages.configuration_metadata import Section
from models._projection_model import projection_stack_config
from models._residual_stack import ResidualStackSettings, build_residual_config

PROJECTION_STACK_OPTIONS = {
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
        for name, kind in PROJECTION_STACK_OPTIONS.items()
    },
}


class HaltingProjectionOptions(Enum):
    LINEAR = "linear"
    ADAPTIVE_LINEAR = "adaptive_linear"
    LINEAR_STACK = "linear_stack"


class TerminalRouterOptions(Enum):
    BRANCH = "branch"
    CENTROID = "centroid"


class TerminalBalanceOptions(Enum):
    SIGN = "sign"
    EXACT = "exact"
    HISTOGRAM = "histogram"
    DECAY = "decay"
    GATED = "gated"
    INTEGRAL = "integral"


class TerminalSelectionOptions(Enum):
    PRICE = "price"
    SINKHORN = "sinkhorn"


class ImageSelectionOptions(Enum):
    PRICE = "price"


_TRANSPORT_OPTIONS = {
    "CLUSTER_TERMINAL_TRANSPORT_PROBABILITY": (float | None, None),
    "CLUSTER_TERMINAL_TRANSPORT_TEMPERATURE": (float | None, None),
    "CLUSTER_TERMINAL_TRANSPORT_SOFTMAX": (bool | None, None),
}


_GAIN_OPTIONS = (
    TerminalBalanceOptions.SIGN,
    TerminalBalanceOptions.INTEGRAL,
    TerminalBalanceOptions.GATED,
    TerminalBalanceOptions.DECAY,
)
_ROUTING_OPTIONS = {
    "CLUSTER_ENTRY_TOP_K": (int | None, None),
    "CLUSTER_TERMINAL_ROUTER_OPTION": (TerminalRouterOptions | None, None),
    "CLUSTER_TERMINAL_CENTROID_GAIN": (float | None, None),
    "CLUSTER_TERMINAL_CENTROID_RETENTION": (float | None, None),
    "CLUSTER_TERMINAL_SELECTION_OPTION": (TerminalSelectionOptions | None, None),
    "CLUSTER_TERMINAL_PRICE_ITERATIONS": (int | None, None),
    **_TRANSPORT_OPTIONS,
    "CLUSTER_TERMINAL_BALANCING_OPTION": (TerminalBalanceOptions | None, None),
    "CLUSTER_TERMINAL_BALANCING_GAIN": (float | None, None),
    "CLUSTER_TERMINAL_DERIVATIVE_GAIN": (float | None, None),
    "CLUSTER_TERMINAL_SQUARE_ROOT": (bool | None, None),
    "CLUSTER_TERMINAL_HISTOGRAM_BINS": (int | None, None),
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
    "CLUSTER_HALTING_MODEL_OPTION": (HaltingProjectionOptions | None, None),
    "CLUSTER_HALTING_MODEL_CONFIG": (ConfigBase | None, None),
    "CLUSTER_HALTING_MODEL_GENERATOR_DEPTH": (int | None, None),
    "CLUSTER_HALTING_MODEL_GENERATOR_WIDTH": (int | None, None),
    "CLUSTER_HALTING_DROPOUT": (float, 0.0),
    "CLUSTER_HALTING_HIDDEN_STATE_MODE": (
        HaltingHiddenStateModeOptions,
        HaltingHiddenStateModeOptions.RAW,
    ),
    "CLUSTER_HALTING_OUTPUT_DIM": (int, 2),
    **{
        f"CLUSTER_HALTING_STACK_{name}": (kind, None)
        for name, kind in PROJECTION_STACK_OPTIONS.items()
    },
}
_OPTIONS_BY_SECTION = (
    (None, _CAPACITY_OPTIONS),
    ("Routing Tree", _TREE_OPTIONS),
    ("Terminal Router", _ROUTER_OPTIONS),
    ("Entry Router", _ENTRY_OPTIONS),
    ("Routing", _ROUTING_OPTIONS),
    ("Terminal Sampler", _SAMPLER_OPTIONS),
    ("Halting", _HALTING_OPTIONS),
)
ADVANCED_CLUSTER_DEFAULTS = {
    key: default
    for _, options in _OPTIONS_BY_SECTION
    for key, (_, default) in options.items()
}


def declare_advanced_cluster_defaults(
    namespace: dict[str, Any],
    section: Section,
    *,
    causal: bool = False,
    tensor: bool = False,
) -> None:
    text = namespace.get("__name__", "").startswith(
        ("models.bert.", "models.transformer.")
    )
    selection_type = TerminalSelectionOptions if text else ImageSelectionOptions
    annotations = namespace["__annotations__"]
    for title, options in _OPTIONS_BY_SECTION:
        group = section if title is None else section.child(title)
        for key, (kind, value) in options.items():
            if key == "CLUSTER_TERMINAL_SELECTION_OPTION":
                kind = selection_type | None
            if key not in namespace:
                namespace[key] = value
                annotations[key] = getitem(cast(Any, Annotated), (kind, group))
    axes = namespace.setdefault("_EXPLICIT_SEARCH_AXES", {})
    weighted = (StickBreakingConfig, SoftHaltingConfig, AdaptiveComputationTimeConfig)
    for selector in ("HALTING_OPTION", "RECURRENT_HALTING_OPTION"):
        if selector in namespace:
            axes[selector] = weighted
    if not causal:
        axes["CLUSTER_HALTING_OPTION"] = weighted
        axes["CLUSTER_HALTING_MODEL_OPTION"] = tuple(HaltingProjectionOptions)
        axes["CLUSTER_TERMINAL_ROUTER_OPTION"] = tuple(TerminalRouterOptions)
        axes["CLUSTER_TERMINAL_BALANCING_OPTION"] = tuple(TerminalBalanceOptions)
        applicability = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
        if namespace.get("__name__", "").startswith(
            ("models.parametric.", "models.transformer.")
        ):
            applicability.setdefault("RECURRENT_STACK_HALTING_FLAG", {}).update(
                {"RECURRENT_FLAG": (True,)}
            )
            for key in ("RECURRENT_HALTING_OPTION", "RECURRENT_HALTING_THRESHOLD"):
                applicability.setdefault(key, {}).update(
                    {"RECURRENT_STACK_HALTING_FLAG": (True,)}
                )
            if "HALTING_OPTION" in namespace:
                applicability["HALTING_OPTION"] = {"STACK_HALTING_FLAG": (True,)}
        for field in _HALTING_OPTIONS:
            applicability[field] = {
                "CLUSTER_FLAG": (True,),
                "CLUSTER_HALTING_FLAG": (True,),
            }
            if not tensor:
                applicability[field]["CLUSTER_ROUTING_MODE"] = (
                    NeuronSequenceRoutingOptions.LEARNED,
                )
        for field in (
            "CLUSTER_HALTING_DROPOUT",
            "CLUSTER_HALTING_OUTPUT_DIM",
            "CLUSTER_HALTING_PONDER_COST_WEIGHT",
            "CLUSTER_HALTING_HIDDEN_STATE_MODE",
        ):
            applicability.setdefault(field, {})["CLUSTER_HALTING_OPTION"] = (
                StickBreakingConfig,
                SoftHaltingConfig,
            )
        for field in (
            "CLUSTER_HALTING_MODEL_GENERATOR_DEPTH",
            "CLUSTER_HALTING_MODEL_GENERATOR_WIDTH",
        ):
            applicability[field]["CLUSTER_HALTING_MODEL_OPTION"] = (
                HaltingProjectionOptions.ADAPTIVE_LINEAR,
            )
        applicability["CLUSTER_HALTING_MODEL_CONFIG"][
            "CLUSTER_HALTING_MODEL_OPTION"
        ] = (None,)
        if not text:
            namespace["CONFIG_OVERRIDE_SKIP_KEYS"] = set(
                namespace.get("CONFIG_OVERRIDE_SKIP_KEYS", ())
            ) | set(_TRANSPORT_OPTIONS)
        for key in (*_ROUTING_OPTIONS, *_ENTRY_OPTIONS, *_ROUTER_OPTIONS):
            if key in _TRANSPORT_OPTIONS and not text:
                continue
            applicability[key] = {"CLUSTER_FLAG": (True,)}
            if not tensor:
                applicability[key]["CLUSTER_ROUTING_MODE"] = (
                    NeuronSequenceRoutingOptions.LEARNED,
                )
        applicability["CLUSTER_TERMINAL_BALANCING_GAIN"][
            "CLUSTER_TERMINAL_BALANCING_OPTION"
        ] = _GAIN_OPTIONS
        applicability["CLUSTER_TERMINAL_DERIVATIVE_GAIN"][
            "CLUSTER_TERMINAL_BALANCING_OPTION"
        ] = (TerminalBalanceOptions.GATED,)
        applicability["CLUSTER_TERMINAL_SQUARE_ROOT"][
            "CLUSTER_TERMINAL_BALANCING_OPTION"
        ] = (TerminalBalanceOptions.DECAY,)
        applicability["CLUSTER_TERMINAL_HISTOGRAM_BINS"][
            "CLUSTER_TERMINAL_BALANCING_OPTION"
        ] = (TerminalBalanceOptions.HISTOGRAM,)
        applicability["CLUSTER_TERMINAL_BALANCING_OPTION"][
            "CLUSTER_TERMINAL_SELECTION_OPTION"
        ] = (None,)
        for key in (
            "CLUSTER_TERMINAL_SELECTION_OPTION",
            "CLUSTER_TERMINAL_BALANCING_OPTION",
        ):
            applicability[key]["CLUSTER_TERMINAL_ROUTER_OPTION"] = (None,)
        axes["CLUSTER_TERMINAL_SELECTION_OPTION"] = tuple(selection_type)
        applicability["CLUSTER_TERMINAL_PRICE_ITERATIONS"][
            "CLUSTER_TERMINAL_SELECTION_OPTION"
        ] = (selection_type.PRICE,)
        for key in (
            "CLUSTER_TERMINAL_CENTROID_GAIN",
            "CLUSTER_TERMINAL_CENTROID_RETENTION",
        ):
            applicability[key]["CLUSTER_TERMINAL_ROUTER_OPTION"] = (
                TerminalRouterOptions.CENTROID,
            )
        for key in _ROUTER_OPTIONS:
            applicability[key]["CLUSTER_TERMINAL_ROUTER_OPTION"] = (
                None,
                TerminalRouterOptions.BRANCH,
            )
        if text:
            for key in _TRANSPORT_OPTIONS:
                applicability[key]["CLUSTER_TERMINAL_SELECTION_OPTION"] = (
                    TerminalSelectionOptions.SINKHORN,
                )
    for option in (
        AdditiveResidualConfig,
        AttentionResidualConfig,
        AdaptiveComputationTimeConfig,
        SoftHaltingConfig,
        StickBreakingConfig,
        WeightedBlendResidualConfig,
        WeightedResidualConfig,
    ):
        namespace.setdefault(option.__name__, option)

    from models._adaptive_config_types import adaptive_config_types

    router_types = adaptive_config_types()
    object_types = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
    object_types.setdefault("CLUSTER_HALTING_MODEL_CONFIG", router_types)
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


def configure_projection_stack(
    config: ConfigBase | None, prefix: str, options: Mapping[str, Any]
) -> ConfigBase | None:
    overrides = {
        key.lower(): options[f"{prefix}{key}"]
        for key in PROJECTION_STACK_OPTIONS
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


def validate_routing_options(options: Mapping[str, Any], enabled: bool) -> None:
    for field in (
        "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG",
        "CLUSTER_ENTRY_ROUTER_MODEL_CONFIG",
    ):
        if field in options and not isinstance(
            options[field],
            (
                LinearLayerConfig,
                LayerConfig,
                LayerStackConfig,
                RecurrentCompositionConfig,
            ),
        ):
            raise ValueError(f"{field} requires a layer or stack projection model.")
    if (
        not enabled
        and (_ROUTING_OPTIONS.keys() | _ROUTER_OPTIONS.keys() | _ENTRY_OPTIONS.keys())
        & options.keys()
    ):
        raise ValueError("Routing controls require cluster_flag.")
    option = options.get("CLUSTER_TERMINAL_BALANCING_OPTION")
    selection = options.get("CLUSTER_TERMINAL_SELECTION_OPTION")
    if options.get("CLUSTER_TERMINAL_ROUTER_OPTION") is TerminalRouterOptions.CENTROID:
        if _ROUTER_OPTIONS.keys() & options.keys():
            raise ValueError("CENTROID has no projection model.")
    elif (
        "CLUSTER_TERMINAL_CENTROID_GAIN" in options
        or "CLUSTER_TERMINAL_CENTROID_RETENTION" in options
    ):
        raise ValueError("Centroid settings require CENTROID.")
    if (
        _TRANSPORT_OPTIONS.keys() & options.keys()
        and selection is not TerminalSelectionOptions.SINKHORN
    ):
        raise ValueError("Transport settings require SINKHORN.")
    if "CLUSTER_TERMINAL_PRICE_ITERATIONS" in options and selection not in (
        TerminalSelectionOptions.PRICE,
        ImageSelectionOptions.PRICE,
    ):
        raise ValueError("CLUSTER_TERMINAL_PRICE_ITERATIONS requires PRICE.")
    if (
        "CLUSTER_TERMINAL_DERIVATIVE_GAIN" in options
        and option is not TerminalBalanceOptions.GATED
    ):
        raise ValueError("CLUSTER_TERMINAL_DERIVATIVE_GAIN requires GATED.")
    if (
        "CLUSTER_TERMINAL_SQUARE_ROOT" in options
        and option is not TerminalBalanceOptions.DECAY
    ):
        raise ValueError("CLUSTER_TERMINAL_SQUARE_ROOT requires DECAY.")
    if (
        "CLUSTER_TERMINAL_HISTOGRAM_BINS" in options
        and option is not TerminalBalanceOptions.HISTOGRAM
    ):
        raise ValueError("CLUSTER_TERMINAL_HISTOGRAM_BINS requires HISTOGRAM.")
    if option not in _GAIN_OPTIONS and "CLUSTER_TERMINAL_BALANCING_GAIN" in options:
        raise ValueError("Set cluster_terminal_balancing_option before its gain.")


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
        model_config = custom
    else:
        model_config = router.model_config
    model_config = configure_projection_stack(
        model_config, "CLUSTER_TERMINAL_ROUTER_", options
    )
    router = replace(
        router,
        model_config=model_config,
        noisy_topk_flag=sampler_overrides.get(
            "noisy_topk_flag", router.noisy_topk_flag
        ),
    )
    option = options.get("CLUSTER_TERMINAL_BALANCING_OPTION")
    if option is TerminalBalanceOptions.SIGN:
        sampler_overrides["balancing_config"] = SignBalanceConfig(
            gain=options.get("CLUSTER_TERMINAL_BALANCING_GAIN", 0.001)
        )
    elif option is TerminalBalanceOptions.INTEGRAL:
        sampler_overrides["balancing_config"] = IntegralBalanceConfig(
            gain=options.get("CLUSTER_TERMINAL_BALANCING_GAIN", 0.001)
        )
    elif option is TerminalBalanceOptions.GATED:
        sampler_overrides["balancing_config"] = GatedBalanceConfig(
            gain=options.get("CLUSTER_TERMINAL_BALANCING_GAIN", 0.006),
            derivative_gain=options.get("CLUSTER_TERMINAL_DERIVATIVE_GAIN", 0.006),
        )
    elif option is TerminalBalanceOptions.DECAY:
        sampler_overrides["balancing_config"] = DecayBalanceConfig(
            gain=options.get("CLUSTER_TERMINAL_BALANCING_GAIN", 0.001),
            square_root=options.get("CLUSTER_TERMINAL_SQUARE_ROOT", True),
        )
    elif option is TerminalBalanceOptions.HISTOGRAM:
        sampler_overrides["balancing_config"] = HistogramBalanceConfig(
            bins=options.get("CLUSTER_TERMINAL_HISTOGRAM_BINS", 1000)
        )
    elif option is TerminalBalanceOptions.EXACT:
        sampler_overrides["balancing_config"] = ExactBalanceConfig()
        sampler_overrides.setdefault("normalize_probabilities_flag", False)
    selection = options.get("CLUSTER_TERMINAL_SELECTION_OPTION")
    if selection is TerminalSelectionOptions.SINKHORN:
        sampler_overrides["selection_config"] = SinkhornSelectionConfig(
            probability=options.get("CLUSTER_TERMINAL_TRANSPORT_PROBABILITY", 0.001),
            temperature=options.get("CLUSTER_TERMINAL_TRANSPORT_TEMPERATURE", 0.5),
            softmax=options.get("CLUSTER_TERMINAL_TRANSPORT_SOFTMAX", False),
        )
    elif selection in (TerminalSelectionOptions.PRICE, ImageSelectionOptions.PRICE):
        sampler_overrides["selection_config"] = PriceSelectionConfig(
            iterations=options.get("CLUSTER_TERMINAL_PRICE_ITERATIONS", 14)
        )
    if options.get("CLUSTER_TERMINAL_ROUTER_OPTION") is TerminalRouterOptions.BRANCH:
        router = BranchRouterConfig(
            input_dim=router.input_dim,
            num_experts=router.num_experts,
            noisy_topk_flag=router.noisy_topk_flag,
            model_config=router.model_config,
        )
    elif (
        options.get("CLUSTER_TERMINAL_ROUTER_OPTION") is TerminalRouterOptions.CENTROID
    ):
        sampler_overrides.setdefault("normalize_probabilities_flag", False)
        router = CentroidRouterConfig(
            input_dim=router.input_dim,
            num_experts=router.num_experts,
            noisy_topk_flag=False,
            retention=options.get("CLUSTER_TERMINAL_CENTROID_RETENTION", 0.99),
            gain=options.get("CLUSTER_TERMINAL_CENTROID_GAIN", 0.001),
        )
    return replace(sampler, router_config=router, **sampler_overrides)


def _entry_sampler(
    cluster: NeuronClusterConfig,
    width: int,
    config: ConfigBase | None,
    top_k: int | None,
) -> SamplerConfig:
    x = cluster.initial_x_axis_total_neurons or cluster.x_axis_total_neurons
    y = cluster.initial_y_axis_total_neurons or cluster.y_axis_total_neurons
    outputs = x * y
    sampler = (
        cluster.entry_sampler_config
        or cluster.neuron_config.terminal_config.sampler_config
    )
    if top_k is None:
        top_k = min(sampler.top_k, outputs)
    if not 1 <= top_k <= outputs:
        raise ValueError("cluster_entry_top_k must fit the initial entry plane.")
    return replace(
        sampler,
        num_experts=outputs,
        top_k=top_k,
        normalize_probabilities_flag=top_k > 1,
        num_topk_samples=min(sampler.num_topk_samples, top_k),
        router_config=RouterConfig(
            input_dim=width,
            num_experts=outputs,
            noisy_topk_flag=sampler.noisy_topk_flag,
            model_config=config
            if config is not None
            else sampler.router_config.model_config,
        ),
    )


def validate_halting_options(
    options: Mapping[str, Any], supplied: Mapping[str, Any], enabled: bool
) -> None:
    act = options.get("CLUSTER_HALTING_OPTION") is AdaptiveComputationTimeConfig
    if (
        act or any(key.startswith("CLUSTER_HALTING_MODEL_") for key in options)
    ) and not enabled:
        raise ValueError(
            "Set cluster_flag and cluster_halting_flag to enable a learned halting gate."
        )
    if act:
        if supplied.get("cluster_halting_ponder_cost_weight", 0.0) != 0.0:
            raise ValueError("Adaptive computation time requires zero ponder cost.")
        if supplied.get("cluster_halting_output_dim", 1) != 1:
            raise ValueError("Adaptive computation time requires one scalar output.")
        if (
            "CLUSTER_HALTING_DROPOUT" in options
            or "CLUSTER_HALTING_HIDDEN_STATE_MODE" in options
        ):
            raise ValueError(
                "Adaptive computation time requires raw states and zero dedicated dropout."
            )
    projection = options.get("CLUSTER_HALTING_MODEL_OPTION")
    if projection is not None and "CLUSTER_HALTING_MODEL_CONFIG" in options:
        raise ValueError(
            "Select either a halting projection option or a custom model config."
        )
    for key in (
        "CLUSTER_HALTING_MODEL_GENERATOR_WIDTH",
        "CLUSTER_HALTING_MODEL_GENERATOR_DEPTH",
    ):
        if key in options and (
            projection is not HaltingProjectionOptions.ADAPTIVE_LINEAR
            or options[key] <= 0
        ):
            raise ValueError(f"{key} requires ADAPTIVE_LINEAR and a positive integer.")


def _halting_config(config: HaltingConfig, options: Mapping[str, Any]) -> HaltingConfig:
    option = options.get("CLUSTER_HALTING_OPTION", type(config))
    act = option is AdaptiveComputationTimeConfig
    outputs = 1 if act else options.get("CLUSTER_HALTING_OUTPUT_DIM", 2)
    gate = config.halting_gate_config
    if not isinstance(gate, LayerStackConfig) or gate.layer_config is None:
        raise ValueError("A cluster halting gate requires a layer stack.")
    base_layer = gate.layer_config
    projection = options.get("CLUSTER_HALTING_MODEL_CONFIG")
    if (
        options.get("CLUSTER_HALTING_MODEL_OPTION")
        is HaltingProjectionOptions.ADAPTIVE_LINEAR
    ):
        generator = projection_stack_config(
            LinearLayerConfig(bias_flag=True),
            hidden_dim=options.get(
                "CLUSTER_HALTING_MODEL_GENERATOR_WIDTH", config.input_dim
            ),
            num_layers=options.get("CLUSTER_HALTING_MODEL_GENERATOR_DEPTH", 1),
        )
        projection = AdaptiveLinearLayerConfig(
            bias_flag=False,
            adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
                weight_config=OuterProductDynamicWeightConfig(
                    share_generator_flag=False,
                    generator_depth=1,
                    model_config=generator,
                )
            ),
        )
    if act and projection is not None:
        gate = replace(gate, last_layer_bias_option=LastLayerBiasOptions.DEFAULT)
    if act and isinstance(projection, (LayerConfig, LinearLayerConfig)):
        if projection.input_dim not in (
            None,
            config.input_dim,
        ) or projection.output_dim not in (None, 1):
            raise ValueError(
                "An ACT projection requires input_dim matching the model width and output_dim=1."
            )
    if isinstance(projection, LayerStackConfig):
        gate = projection
    elif isinstance(projection, LayerConfig):
        gate = replace(gate, layer_config=projection)
    elif isinstance(projection, LinearLayerConfig):
        gate = replace(
            gate, layer_config=replace(base_layer, layer_model_config=projection)
        )
    elif projection is not None:
        raise ValueError(
            "Cluster halting requires a linear projection, layer or layer stack."
        )
    gate = configure_projection_stack(gate, "CLUSTER_HALTING_STACK_", options)
    assert isinstance(gate, LayerStackConfig)
    if act and isinstance(projection, LayerStackConfig):
        gate = HaltingConfig.scalar_gate_stack(gate, config.input_dim)
    else:
        gate = replace(gate, input_dim=config.input_dim, output_dim=outputs)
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
        ponder_cost_weight=0.0 if act else config.ponder_cost_weight,
        min_steps=config.min_steps,
    )


def apply_advanced_cluster_controls(
    cluster: NeuronClusterConfig, width: int, options: Mapping[str, Any]
) -> NeuronClusterConfig:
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
    if sampler.has_routing_policy:
        if tree or cluster.routing_balance_loss_weight:
            raise ValueError(
                "Routing variants require a flat Terminal and zero routing_balance_loss_weight."
            )
        if sampler.top_k != options.get("CLUSTER_TERMINAL_TOP_K", sampler.top_k):
            raise ValueError("cluster_terminal_top_k exceeds available connections.")
        if isinstance(sampler.router_config, CentroidRouterConfig) and (
            options.get("CLUSTER_BEAM_WIDTH", 1) != 1
            or (
                cluster.learning_config is not None
                and isinstance(
                    cluster.learning_config.exit, WeightedReadinessVoteConfig
                )
            )
        ):
            raise ValueError(
                "Signed centroid gates require beam width one and no readiness vote."
            )
        sampler.validate_for_router_input_dim(width)
    entry = options.get("CLUSTER_ENTRY_ROUTER_MODEL_CONFIG")
    entry_k = options.get("CLUSTER_ENTRY_TOP_K")
    if entry is not None or entry_k is not None or sampler.has_routing_policy:
        updates["entry_sampler_config"] = _entry_sampler(cluster, width, entry, entry_k)
    if cluster.halting_config is not None:
        updates["halting_config"] = _halting_config(cluster.halting_config, options)
    return replace(cluster, **updates)
