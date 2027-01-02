from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from operator import getitem
from types import ModuleType
from typing import Annotated, Any, cast, get_type_hints

from emperor.attention import MultiHeadAttentionConfig
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    DecoderOptions,
    RestorationOptions,
)
from emperor.config import ConfigBase
from emperor.halting import (
    AccelerationConfig,
    AdaptiveComputationTimeConfig,
    ContinuousStabilityConfig,
    HaltingHiddenStateModeOptions,
    PredictionConfig,
    StickBreakingConfig,
)
from emperor.layers import (
    ActivationOptions,
    AttentionResidualConfig,
    InnerThinkingRecurrentConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    AxonsConfig,
    NeuronClusterConfig,
    NeuronConfig,
    NeuronHaltingGranularityOptions,
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
    NucleusConfig,
    TerminalConfig,
    TerminalConnectionShapeOptions,
    TerminalRangeOptions,
)
from emperor.sampler import RouterConfig, SamplerConfig
from emperor.transformer import TransformerEncoderLayerConfig
from model_runtime.packages.configuration import iter_supported_config_keys
from model_runtime.packages.configuration_metadata import Section
from model_runtime.packages.runtime_defaults import RuntimeDefaultsSpec
from model_runtime.packages.runtime_values import validate_runtime_default_value_types
from models import _sequence_expansion
from models._adaptive_config_types import recurrent_config_types
from models._attention_settings import strict_float_validation
from models._compression import (
    declare_restoration_options,
    declare_stack_compression,
    resolve_compression,
    restoration_updates,
    sequence_compression,
    validate_compression_width,
)
from models._local_learning import LocalLearningOptions
from models._stopping import ClusterStoppingOptions

_CLUSTER_DEFAULTS = {
    "routing_mode": NeuronSequenceRoutingOptions.SEQUENTIAL,
    "adaptive_router_flag": False,
    "routing_balance_loss_weight": 0.0,
    "x_axis_total_neurons": 1,
    "y_axis_total_neurons": 1,
    "z_axis_total_neurons": 1,
    "initial_x_axis_total_neurons": None,
    "initial_y_axis_total_neurons": None,
    "initial_z_axis_total_neurons": None,
    "nucleus_compression_flag": False,
    "nucleus_compression_slots": 32,
    "nucleus_compression_config": None,
    "nucleus_compression_option": None,
    "nucleus_compression_share_parameters_flag": None,
    "attention_residual_flag": False,
    "max_steps": 2,
    "terminal_top_k": 1,
    "terminal_xy_axis_range": TerminalRangeOptions.ONE,
    "terminal_z_axis_range": TerminalRangeOptions.ONE,
    "halting_flag": False,
    "halting_threshold": 0.999,
    "halting_min_steps": 1,
    "halting_ponder_cost_weight": 1.0,
    "growth_threshold": None,
    "growth_local_maturity_flag": False,
    "growth_warmup_steps": None,
    "pruning_threshold": None,
}


@dataclass(frozen=True)
class ClusterOptions:
    routing_mode: NeuronSequenceRoutingOptions | None
    adaptive_router_flag: bool = field(default=False, kw_only=True)
    routing_balance_loss_weight: float = field(default=0.0, kw_only=True)
    x_axis_total_neurons: int
    y_axis_total_neurons: int
    z_axis_total_neurons: int
    initial_x_axis_total_neurons: int | None
    initial_y_axis_total_neurons: int | None
    initial_z_axis_total_neurons: int | None
    nucleus_compression_flag: bool = field(default=False, kw_only=True)
    nucleus_compression_slots: int = field(default=32, kw_only=True)
    nucleus_compression_config: CompressionConfig | None = field(
        default=None, kw_only=True
    )
    nucleus_compression_option: CompressionOptions | None = field(
        default=None, kw_only=True
    )
    nucleus_compression_decoder_option: DecoderOptions | None = field(
        default=None, kw_only=True
    )
    nucleus_compression_share_parameters_flag: bool | None = field(
        default=None, kw_only=True
    )
    nucleus_compression_restoration_option: RestorationOptions | None = field(
        default=None, kw_only=True
    )
    nucleus_compression_generator_gate_flag: bool | None = field(
        default=None, kw_only=True
    )
    attention_residual_flag: bool
    residual_query_model_config: LayerStackConfig | LinearLayerConfig | None = field(
        default=None, kw_only=True
    )
    halting_owner: NeuronHaltingOwnerOptions = field(
        default=NeuronHaltingOwnerOptions.CLUSTER, kw_only=True
    )
    halting_granularity: NeuronHaltingGranularityOptions = field(
        default=NeuronHaltingGranularityOptions.SEQUENCE, kw_only=True
    )
    max_steps: int
    terminal_top_k: int
    terminal_xy_axis_range: TerminalRangeOptions
    terminal_z_axis_range: TerminalRangeOptions
    halting_flag: bool
    halting_threshold: float
    halting_min_steps: int
    halting_ponder_cost_weight: float
    growth_threshold: int | None
    growth_local_maturity_flag: bool = field(default=False, kw_only=True)
    growth_warmup_steps: int | None
    pruning_threshold: int | None
    nucleus_acceleration_threshold: float | None = field(default=None, kw_only=True)
    stopping_config: PredictionConfig | ContinuousStabilityConfig | None = field(
        default=None, kw_only=True
    )
    advanced: Mapping[str, object] = field(
        default_factory=dict[str, object], kw_only=True
    )
    local_learning_options: LocalLearningOptions | None = field(
        default=None, kw_only=True
    )

    def __post_init__(self) -> None:
        self._validate_route_models()
        validation = strict_float_validation(__package__)
        validation.positive_integer("x_axis_total_neurons", self.x_axis_total_neurons)
        NeuronClusterConfig.validate_routing_balance_loss_weight(
            self.routing_balance_loss_weight, self.routing_mode
        )
        validation.positive_integer("y_axis_total_neurons", self.y_axis_total_neurons)
        validation.positive_integer("z_axis_total_neurons", self.z_axis_total_neurons)
        validation.positive_integer(
            "cluster_nucleus_compression_slots", self.nucleus_compression_slots
        )
        validation.positive_integer("max_steps", self.max_steps)
        validation.positive_integer("terminal_top_k", self.terminal_top_k)
        validation.positive_integer("halting_min_steps", self.halting_min_steps)
        validation.halting_threshold("halting_threshold", self.halting_threshold)
        validation.nonnegative_float(
            "halting_ponder_cost_weight", self.halting_ponder_cost_weight
        )
        if self.stopping_config is not None:
            if self.halting_flag or self.advanced.get("CLUSTER_BEAM_WIDTH", 1) != 1:
                raise ValueError(
                    "Cluster stopping requires beam width one and no weighted gate."
                )
            if self.routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
                raise ValueError("Cluster stopping requires learned routing.")
            if (
                self.local_learning_options
                and self.local_learning_options.readiness_flag
            ):
                raise ValueError("Cluster stopping cannot replace a readiness vote.")
        if self.local_learning_options is not None:
            self.local_learning_options.validate_cluster(self)

    def _validate_route_models(self) -> None:
        from models._cluster_controls import TerminalRouterOptions

        winner = self.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON
        if (
            self.halting_granularity is NeuronHaltingGranularityOptions.TOKEN
            and not winner
        ):
            raise ValueError(
                "TOKEN halting requires cluster_halting_owner=WINNING_NEURON."
            )
        if not winner and self.residual_query_model_config is None:
            return
        if winner and (
            not self.halting_flag
            or self.advanced.get("CLUSTER_HALTING_OPTION")
            is not AdaptiveComputationTimeConfig
        ):
            raise ValueError(
                "WINNING_NEURON requires cluster_halting_flag and AdaptiveComputationTimeConfig."
            )
        if (
            self.residual_query_model_config is not None
            and not self.attention_residual_flag
        ):
            raise ValueError(
                "cluster_residual_query_model_config requires cluster_attention_residual_flag."
            )
        if (
            self.routing_mode is not NeuronSequenceRoutingOptions.LEARNED
            or self.advanced.get("CLUSTER_BEAM_WIDTH", 1) != 1
        ):
            raise ValueError(
                "Winner ACT and route query models require LEARNED sequence routing with beam width one."
            )
        if (
            self.advanced.get("CLUSTER_TERMINAL_ROUTER_OPTION")
            is TerminalRouterOptions.CENTROID
            or "CLUSTER_TERMINAL_ROUTING_TREE_DEPTH" in self.advanced
        ):
            raise ValueError(
                "Winner ACT and route query models require flat probability-based routing."
            )
        if self.local_learning_options is not None:
            raise ValueError(
                "Winner ACT and route query models do not support local learning."
            )

    def configure_nucleus(self, stage: ConfigBase) -> ConfigBase:
        if self.nucleus_acceleration_threshold is None:
            return stage
        if not isinstance(stage, RecurrentCompositionConfig) or isinstance(
            stage, InnerThinkingRecurrentConfig
        ):
            raise ValueError(
                "Nucleus acceleration requires an answer-producing recurrent stage."
            )
        if stage.halting_config is not None:
            raise ValueError(
                "Nucleus acceleration cannot coexist with weighted recurrent halting."
            )
        growth, layers = _sequence_expansion.expansion_schedule(stage)
        if growth or any(
            getattr(
                getattr(layer, "attention_config", None),
                "causal_attention_mask_flag",
                False,
            )
            for layer in layers
        ):
            raise ValueError("Nucleus acceleration requires noncausal fixed positions.")
        return replace(
            stage,
            stopping_config=AccelerationConfig(self.nucleus_acceleration_threshold),
        )

    @property
    def max_visits(self) -> int:
        if self.routing_mode is NeuronSequenceRoutingOptions.LEARNED:
            return self.max_steps + 1
        return (
            (self.initial_x_axis_total_neurons or self.x_axis_total_neurons)
            * (self.initial_y_axis_total_neurons or self.y_axis_total_neurons)
            * (self.initial_z_axis_total_neurons or self.z_axis_total_neurons)
        )


_SEQUENCE_ONLY = frozenset(
    {
        "routing_mode",
        "nucleus_compression_flag",
        "nucleus_compression_slots",
        "nucleus_compression_config",
        "nucleus_compression_option",
        "nucleus_compression_share_parameters_flag",
        "attention_residual_flag",
        "adaptive_router_flag",
    }
)
_CAUSAL_EXCLUSIONS = _SEQUENCE_ONLY | {
    "halting_flag",
    "halting_threshold",
    "halting_min_steps",
    "halting_ponder_cost_weight",
    "growth_threshold",
    "growth_local_maturity_flag",
    "growth_warmup_steps",
    "pruning_threshold",
    "routing_balance_loss_weight",
    "max_steps",
    "terminal_top_k",
    "terminal_xy_axis_range",
    "terminal_z_axis_range",
}


def declare_cluster_defaults(
    namespace: dict[str, Any],
    *,
    adaptive_router: bool = False,
    causal: bool = False,
    tensor: bool = False,
) -> None:
    from models._cluster_controls import (
        ADVANCED_CLUSTER_DEFAULTS,
        declare_advanced_cluster_defaults,
    )

    declare_stack_compression(namespace, tensor=tensor)
    section = Section(("Neuron Cluster",))
    annotations = namespace["__annotations__"]
    namespace["CLUSTER_FLAG"] = False
    annotations["CLUSTER_FLAG"] = Annotated[bool, section]
    option_types = get_type_hints(ClusterOptions)
    option_types["routing_mode"] = NeuronSequenceRoutingOptions
    hidden = set(_CAUSAL_EXCLUSIONS if causal else _SEQUENCE_ONLY if tensor else ())
    if not adaptive_router:
        hidden.add("adaptive_router_flag")
    for name, value in _CLUSTER_DEFAULTS.items():
        key = f"CLUSTER_{name.upper()}"
        namespace[key] = None if tensor and name == "routing_mode" else value
        annotations[key] = getitem(cast(Any, Annotated), (option_types[name], section))
    if not tensor and not causal:
        # ModelPackage resolves named models with the same preset and dataset
        # as the enclosing encoder. The flat builder sees one model at a time.
        namespace["CLUSTER_REGIONS"] = None
        annotations["CLUSTER_REGIONS"] = Annotated[str | None, section.child("Regions")]
        namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})["CLUSTER_REGIONS"] = {
            "CLUSTER_FLAG": (True,)
        }
        namespace["CLUSTER_HALTING_OWNER"] = NeuronHaltingOwnerOptions.CLUSTER
        annotations["CLUSTER_HALTING_OWNER"] = Annotated[
            NeuronHaltingOwnerOptions, section.child("Halting")
        ]
        applicability = namespace["CONFIG_FIELD_APPLICABILITY"]
        applicability["CLUSTER_HALTING_OWNER"] = {
            "CLUSTER_FLAG": (True,),
            "CLUSTER_ROUTING_MODE": (NeuronSequenceRoutingOptions.LEARNED,),
            "CLUSTER_HALTING_FLAG": (True,),
            "CLUSTER_HALTING_OPTION": (AdaptiveComputationTimeConfig,),
        }
        namespace["CLUSTER_HALTING_GRANULARITY"] = (
            NeuronHaltingGranularityOptions.SEQUENCE
        )
        annotations["CLUSTER_HALTING_GRANULARITY"] = Annotated[
            NeuronHaltingGranularityOptions, section.child("Halting")
        ]
        applicability["CLUSTER_HALTING_GRANULARITY"] = {
            **applicability["CLUSTER_HALTING_OWNER"],
            "CLUSTER_HALTING_OWNER": (NeuronHaltingOwnerOptions.WINNING_NEURON,),
        }
        namespace.setdefault("_CONFIG_OBJECT_TYPES", {})[
            "CLUSTER_NUCLEUS_COMPRESSION_CONFIG"
        ] = recurrent_config_types()
        for suffix in ("CONFIG", "OPTION", "SHARE_PARAMETERS_FLAG", "SLOTS"):
            namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})[
                f"CLUSTER_NUCLEUS_COMPRESSION_{suffix}"
            ] = {"CLUSTER_FLAG": (True,), "CLUSTER_NUCLEUS_COMPRESSION_FLAG": (True,)}
        declare_restoration_options(
            namespace,
            "CLUSTER_NUCLEUS_COMPRESSION",
            "CLUSTER_FLAG",
            "CLUSTER_NUCLEUS_COMPRESSION_FLAG",
        )
    declare_advanced_cluster_defaults(namespace, section, causal=causal, tensor=tensor)
    if not causal:
        LocalLearningOptions.declare(
            namespace, section.child("Local Learning"), tensor=tensor
        )
        if not namespace["__name__"].startswith(
            ("models.bert.", "models.transformer.")
        ):
            ClusterStoppingOptions.declare(
                namespace, section.child("Stopping"), tensor=tensor
            )
        key = "CLUSTER_NUCLEUS_ACCELERATION_THRESHOLD"
        namespace[key] = None
        annotations[key] = Annotated[float | None, section.child("Stopping")]
        rules: dict[str, tuple[object, ...]] = {"CLUSTER_FLAG": (True,)}
        for controller, value in (
            ("RECURRENT_FLAG", True),
            ("RECURRENT_STACK_HALTING_FLAG", False),
            ("SEQUENCE_EXPANSION_FLAG", False),
        ):
            if controller in namespace and controller not in namespace.get(
                "CONFIG_SCHEMA_SKIP_KEYS", ()
            ):
                rules[controller] = (value,)
        namespace["CONFIG_FIELD_APPLICABILITY"][key] = rules
    if hidden or causal:
        namespace["CONFIG_OVERRIDE_SKIP_KEYS"] = (
            set(namespace.get("CONFIG_OVERRIDE_SKIP_KEYS", ()))
            | {f"CLUSTER_{name.upper()}" for name in hidden}
            | (set(ADVANCED_CLUSTER_DEFAULTS) if causal else set())
        )


def pop_optional_cluster_options(
    kwargs: dict[str, Any], config_module: ModuleType
) -> ClusterOptions | None:
    from models._cluster_controls import (
        ADVANCED_CLUSTER_DEFAULTS,
        validate_halting_options,
        validate_routing_options,
    )

    defaults = (
        "CLUSTER_FLAG",
        *(f"CLUSTER_{name.upper()}" for name in _CLUSTER_DEFAULTS),
        *ADVANCED_CLUSTER_DEFAULTS,
    )
    for key in defaults:
        if key not in vars(config_module):
            raise ValueError(f"{config_module.__name__}: missing cluster default {key}")
    supplied = {
        key: value
        for key, value in kwargs.items()
        if key.startswith("cluster_") or RuntimeDefaultsSpec.is_feedback_key(key)
    }
    if supplied:
        allowed = {key.lower() for key in iter_supported_config_keys(config_module)}
        unknown = sorted(supplied.keys() - allowed)
        if unknown:
            fields = ", ".join(repr(key) for key in unknown)
            raise ValueError(
                f"{config_module.__name__}: unknown Runtime Defaults field(s): {fields}"
            )
        validate_runtime_default_value_types(
            supplied, package=config_module.__name__, config_module=config_module
        )
    enabled = kwargs.pop("cluster_flag", config_module.CLUSTER_FLAG)
    if not isinstance(enabled, bool):
        raise TypeError("cluster_flag must be a boolean.")
    values: dict[str, Any] = {}
    for name in _CLUSTER_DEFAULTS:
        key = f"cluster_{name}"
        values[name] = kwargs.pop(key, getattr(config_module, key.upper()))
    for suffix, value in restoration_updates(
        kwargs, config_module, "cluster_nucleus_compression"
    ).items():
        values[f"nucleus_compression_{suffix}"] = value
    spec = values["nucleus_compression_config"]
    if (
        isinstance(spec, CompressionConfig)
        and spec.max_slots is not None
        and "cluster_nucleus_compression_slots" not in supplied
    ):
        values["nucleus_compression_slots"] = spec.max_slots
    advanced = {
        key: value
        for key, default in ADVANCED_CLUSTER_DEFAULTS.items()
        if (value := kwargs.pop(key.lower(), getattr(config_module, key))) != default
    }
    validate_routing_options(advanced, enabled)
    validate_halting_options(advanced, supplied, enabled and values["halting_flag"])
    owner = kwargs.pop(
        "cluster_halting_owner",
        getattr(
            config_module, "CLUSTER_HALTING_OWNER", NeuronHaltingOwnerOptions.CLUSTER
        ),
    )
    if not isinstance(owner, NeuronHaltingOwnerOptions):
        raise TypeError(
            "cluster_halting_owner requires a NeuronHaltingOwnerOptions value."
        )
    granularity = kwargs.pop(
        "cluster_halting_granularity",
        getattr(
            config_module,
            "CLUSTER_HALTING_GRANULARITY",
            NeuronHaltingGranularityOptions.SEQUENCE,
        ),
    )
    if not isinstance(granularity, NeuronHaltingGranularityOptions):
        raise TypeError(
            "cluster_halting_granularity requires a NeuronHaltingGranularityOptions value."
        )
    query = kwargs.pop(
        "cluster_residual_query_model_config",
        getattr(config_module, "CLUSTER_RESIDUAL_QUERY_MODEL_CONFIG", None),
    )
    if not enabled and (
        query is not None
        or owner is NeuronHaltingOwnerOptions.WINNING_NEURON
        or granularity is NeuronHaltingGranularityOptions.TOKEN
    ):
        raise ValueError("Winner ACT and route query models require cluster_flag.")
    values.update(
        halting_owner=owner,
        halting_granularity=granularity,
        residual_query_model_config=query,
    )
    if advanced.get("CLUSTER_BEAM_WIDTH") == 1:
        advanced.pop("CLUSTER_BEAM_WIDTH")
    if "CLUSTER_NUCLEUS_ACCELERATION_THRESHOLD" in vars(config_module):
        threshold = kwargs.pop(
            "cluster_nucleus_acceleration_threshold",
            config_module.CLUSTER_NUCLEUS_ACCELERATION_THRESHOLD,
        )
        if threshold is not None and not enabled:
            raise ValueError("Nucleus acceleration requires cluster_flag.")
        values["nucleus_acceleration_threshold"] = threshold
    if "CLUSTER_STOPPING_OPTION" in vars(config_module):
        values["stopping_config"] = ClusterStoppingOptions.consume(
            kwargs, config_module, enabled
        )
    if "FEEDBACK_OPTION" in vars(config_module):
        values["local_learning_options"] = LocalLearningOptions.consume(
            kwargs, config_module, enabled
        )
    return ClusterOptions(**values, advanced=advanced) if enabled else None


def _projection(
    width: int,
    outputs: int,
    last_bias: LastLayerBiasOptions = LastLayerBiasOptions.DEFAULT,
) -> LayerStackConfig:
    layer_model_config = LinearLayerConfig(bias_flag=True)
    layer_config = LayerConfig(
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        layer_model_config=layer_model_config,
    )
    return LayerStackConfig(
        input_dim=width,
        hidden_dim=width,
        output_dim=outputs,
        num_layers=1,
        last_layer_bias_option=last_bias,
        apply_output_postprocessing_flag=False,
        layer_config=layer_config,
    )


def adaptive_router_template(
    encoder: ConfigBase,
) -> LayerStackConfig:
    _, layers = _sequence_expansion.expansion_schedule(encoder)
    for layer in layers:
        if not isinstance(layer, TransformerEncoderLayerConfig) or not isinstance(
            layer.attention_config, MultiHeadAttentionConfig
        ):
            continue
        projection = layer.attention_config.projection_model_config
        if isinstance(projection, LayerStackConfig):
            return projection
    raise ValueError(
        "cluster_adaptive_router_flag requires an attention projection layer stack"
    )


def sequence_router_template(
    stage: ConfigBase, options: ClusterOptions
) -> LayerStackConfig | None:
    growth, layers = _sequence_expansion.expansion_schedule(stage)
    expansion = _sequence_expansion.expansion_config(stage)
    if growth and (
        not expansion or not expansion.policy or not expansion.policy.before_neuron
    ):
        raise ValueError(
            "This cluster mode requires a fixed token sequence length or NEURON expansion."
        )
    if any(
        getattr(
            getattr(layer, "attention_config", None),
            "causal_attention_mask_flag",
            False,
        )
        for layer in layers
    ) and (
        options.routing_mode is not NeuronSequenceRoutingOptions.SEQUENTIAL
        or options.nucleus_compression_flag
        or options.halting_flag
        or options.attention_residual_flag
    ):
        raise ValueError(
            "Causal attention requires fixed, uncompressed sequential clustering."
        )
    return adaptive_router_template(stage) if options.adaptive_router_flag else None


def _adaptive_projection(template: LayerStackConfig, outputs: int) -> LayerStackConfig:
    if template.layer_config is None:
        raise ValueError(
            "An adaptive cluster router requires a projection layer_config."
        )
    linear = template.layer_config.layer_model_config
    if isinstance(linear, AdaptiveLinearLayerConfig):
        augmentation = linear.adaptive_augmentation_config
        if augmentation is not None and isinstance(
            augmentation.weight_config, MatrixWeightsMixtureConfig
        ):
            augmentation = replace(
                augmentation, output_dim=outputs, grouping_config=None
            )
            linear = replace(
                linear, output_dim=outputs, adaptive_augmentation_config=augmentation
            )
            return replace(
                template,
                output_dim=outputs,
                layer_config=replace(template.layer_config, layer_model_config=linear),
            )
    raise ValueError(
        "cluster_adaptive_router_flag requires MatrixWeightsMixtureConfig "
        "in the encoder attention projection"
    )


def _routing_sampler(
    width: int, outputs: int, top_k: int, template: LayerStackConfig | None
) -> SamplerConfig:
    model_config = (
        _projection(width, outputs)
        if template is None
        else _adaptive_projection(template, outputs)
    )
    router_config = RouterConfig(
        input_dim=width,
        num_experts=outputs,
        noisy_topk_flag=False,
        model_config=model_config,
    )
    return SamplerConfig(
        num_experts=outputs,
        top_k=top_k,
        threshold=0.0,
        filter_above_threshold=False,
        num_topk_samples=0,
        normalize_probabilities_flag=top_k > 1,
        noisy_topk_flag=False,
        coefficient_of_variation_loss_weight=0.0,
        switch_loss_weight=0.0,
        zero_centred_loss_weight=0.0,
        mutual_information_loss_weight=0.0,
        router_config=router_config,
    )


def build_cluster_config(
    encoder: ConfigBase,
    width: int,
    options: ClusterOptions,
    *,
    router_template: LayerStackConfig | None = None,
    tensor: bool = False,
    sequence_length: int | None = None,
) -> NeuronClusterConfig:
    expansion = _sequence_expansion.expansion_config(encoder)
    if (
        options.halting_granularity is NeuronHaltingGranularityOptions.TOKEN
        and expansion is not None
        and (expansion.policy is None or expansion.policy.enabled)
    ):
        raise ValueError(
            "TOKEN halting requires unchanged token positions. Disable sequence expansion."
        )
    if expansion and expansion.policy:
        if tensor or not expansion.policy.before_neuron:
            raise ValueError(
                "Whole-sequence clustering requires the NEURON expansion owner."
            )
        if sequence_length is not None:
            encoder = _sequence_expansion.with_expansion_attention_capacity(
                encoder, sequence_length, passes=options.max_visits
            )
    xy_range = options.terminal_xy_axis_range
    z_range = options.terminal_z_axis_range
    connections = (2 * xy_range.value + 1) ** 2 * (2 * z_range.value + 1)
    terminal_sampler = _routing_sampler(
        width, connections, min(options.terminal_top_k, connections), router_template
    )
    entry_sampler = None
    if router_template is not None:
        initial_x = options.initial_x_axis_total_neurons or options.x_axis_total_neurons
        initial_y = options.initial_y_axis_total_neurons or options.y_axis_total_neurons
        entry_count = initial_x * initial_y
        entry_sampler = _routing_sampler(
            width,
            entry_count,
            min(options.terminal_top_k, entry_count),
            router_template,
        )
    halting = None
    if options.halting_flag:
        halting_gate_config = _projection(width, 2, LastLayerBiasOptions.DISABLED)
        halting = StickBreakingConfig(
            input_dim=width,
            threshold=options.halting_threshold,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
            dropout_probability=0.0,
            min_steps=options.halting_min_steps,
            ponder_cost_weight=options.halting_ponder_cost_weight,
            halting_gate_config=halting_gate_config,
        )
    if not tensor:
        encoder = options.configure_nucleus(encoder)
    compression = None
    if options.nucleus_compression_flag:
        spec = resolve_compression(
            CompressionConfig,
            "cluster_nucleus_compression",
            options.nucleus_compression_config,
            options.nucleus_compression_slots,
            options.nucleus_compression_option,
            axis=CompressionAxisOptions.SEQUENCE,
            share=options.nucleus_compression_share_parameters_flag,
            decoder_option=options.nucleus_compression_decoder_option,
            restoration_option=options.nucleus_compression_restoration_option,
            generator_gate_flag=options.nucleus_compression_generator_gate_flag,
        )
        assert spec is not None
        if spec.input_dim not in (None, width):
            raise ValueError(
                "Nucleus compression input_dim must match the model width."
            )
        compression = sequence_compression(
            replace(spec, input_dim=width), encoder, sequence_length
        )
    nucleus_config = NucleusConfig(model_config=encoder)
    axons_config = AxonsConfig()
    sequence_residual_config = None
    if options.attention_residual_flag:
        query = options.residual_query_model_config
        if query is not None and (
            query.input_dim not in (None, width)
            or query.output_dim not in (None, width)
        ):
            raise ValueError(
                "cluster_residual_query_model_config input_dim and output_dim must match the model width."
            )
        sequence_residual_config = AttentionResidualConfig(
            residual_dim=width, block_size=1, rms_norm_epsilon=1e-06, model_config=query
        )
    terminal_config = TerminalConfig(
        input_dim=width,
        connection_shape=TerminalConnectionShapeOptions.BOX,
        xy_axis_range=xy_range,
        z_axis_range=z_range,
        sampler_config=terminal_sampler,
    )
    neuron_config = NeuronConfig(
        nucleus_config=nucleus_config,
        axons_config=axons_config,
        sequence_compression_config=compression,
        sequence_residual_config=sequence_residual_config,
        terminal_config=terminal_config,
    )
    cluster = NeuronClusterConfig(
        sequence_routing_mode=None if tensor else options.routing_mode,
        routing_balance_loss_weight=options.routing_balance_loss_weight,
        x_axis_total_neurons=options.x_axis_total_neurons,
        y_axis_total_neurons=options.y_axis_total_neurons,
        z_axis_total_neurons=options.z_axis_total_neurons,
        initial_x_axis_total_neurons=options.initial_x_axis_total_neurons,
        initial_y_axis_total_neurons=options.initial_y_axis_total_neurons,
        initial_z_axis_total_neurons=options.initial_z_axis_total_neurons,
        max_steps=options.max_steps,
        halting_config=halting,
        halting_owner=options.halting_owner,
        halting_granularity=options.halting_granularity,
        stopping_config=options.stopping_config,
        entry_sampler_config=entry_sampler,
        growth_threshold=options.growth_threshold,
        growth_local_maturity_flag=options.growth_local_maturity_flag,
        growth_warmup_steps=options.growth_warmup_steps,
        pruning_threshold=options.pruning_threshold,
        neuron_config=neuron_config,
    )
    if expansion is not None and expansion.policy is not None:
        _sequence_expansion.bind_expansion_compression_capacity(cluster)
    if options.local_learning_options is not None:
        cluster = options.local_learning_options.configure(
            cluster,
            width=width,
            terminal_top_k=options.terminal_top_k,
            sequence_length=1 if tensor else sequence_length,
        )
    if not options.advanced:
        return cluster
    if not tensor and options.routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
        raise ValueError(
            "Advanced routing controls require --cluster-routing-mode LEARNED "
            "for sequence models."
        )
    from models._cluster_controls import apply_advanced_cluster_controls

    return apply_advanced_cluster_controls(
        cluster,
        width,
        {
            **{
                f"CLUSTER_{name.upper()}": getattr(options, name)
                for name in _CLUSTER_DEFAULTS
            },
            **options.advanced,
        },
    )


def build_position_preserving_cluster(
    stage: ConfigBase,
    width: int,
    options: ClusterOptions,
    *,
    sequence_length: int | None,
    fixed_image: bool = False,
) -> NeuronClusterConfig:
    cluster = build_cluster_config(
        stage,
        width,
        options,
        router_template=sequence_router_template(stage, options),
        sequence_length=sequence_length,
    )
    assert cluster.neuron_config is not None
    spec = cluster.neuron_config.sequence_compression_config
    if not fixed_image and spec is not None and spec.requires_fixed_sequence:
        if spec.selected_option is CompressionOptions.SUPER_TOKEN:
            raise ValueError("SUPER_TOKEN requires the original image patch grid.")
        raise ValueError(
            "TOKEN_MIXER and PRESERVE_AND_APPEND require a fixed-length image sequence."
        )
    if not fixed_image and spec is not None:
        validate_compression_width(spec, width, sequence_length)
    cluster.sequence_preserve_positions = True
    return cluster


def configure_clustered_encoder(
    encoder: LayerStackConfig | RecurrentLayerConfig,
    width: int,
    options: ClusterOptions | None,
    *,
    configure_stack: Callable[[LayerStackConfig | RecurrentLayerConfig], ConfigBase],
    sequence_length: int,
) -> ConfigBase:
    router_template = (
        adaptive_router_template(encoder)
        if options is not None and options.adaptive_router_flag
        else None
    )
    configured = _sequence_expansion.with_expansion_attention_capacity(
        configure_stack(encoder),
        sequence_length,
        passes=options.max_visits if options is not None else 1,
    )
    if options is None:
        return configured
    return build_cluster_config(
        configured,
        width,
        options,
        router_template=router_template,
        sequence_length=sequence_length,
    )
