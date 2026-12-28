"""Package-level role selection and constraints imposed by the caller."""

from copy import deepcopy
from dataclasses import dataclass, fields, replace
from types import ModuleType
from typing import Any

from emperor.config import ConfigBase
from emperor.layers import (
    AppendOnlyThoughtRecurrentConfig,
    CallStackRecurrentConfig,
    DenoisedBlocksRecurrentConfig,
    EnergyDescentRecurrentConfig,
    EvolvingGraphRecurrentConfig,
    FixedPointRecurrentConfig,
    FlowReasoningRecurrentConfig,
    GlobalWorkspaceRecurrentConfig,
    GuidedParticlesRecurrentConfig,
    HierarchicalReasoningModelRecurrentConfig,
    LatentProgramRecurrentConfig,
    LatentTreeRecurrentConfig,
    LayerStackConfig,
    MultiRateRecurrentConfig,
    PredictiveCorrectionRecurrentConfig,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
    SegmentMemoryRecurrentConfig,
    SynchronyRecurrentConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.transformer import (
    TransformerDecoderLayerConfig,
    TransformerEncoderLayerConfig,
)
from models._adaptive_config_types import recurrent_config_types

# These are choices offered by Model Packages. Construction still belongs to
# the selected configuration's registry owner.
_SHARED_OPTIONS = (MultiRateRecurrentConfig,)
_FULL_CONTEXT_OPTIONS = (
    FixedPointRecurrentConfig,
    GlobalWorkspaceRecurrentConfig,
    EnergyDescentRecurrentConfig,
    GuidedParticlesRecurrentConfig,
    SynchronyRecurrentConfig,
    CallStackRecurrentConfig,
    LatentTreeRecurrentConfig,
    PredictiveCorrectionRecurrentConfig,
)
_LINEAR_OPTIONS = (LatentProgramRecurrentConfig,)
_BERT_OPTIONS = (FlowReasoningRecurrentConfig,)
_BLOCK_OPTIONS = (DenoisedBlocksRecurrentConfig,)
_GPT_OPTIONS = (AppendOnlyThoughtRecurrentConfig,)
_SEQUENCE_OPTIONS = (SegmentMemoryRecurrentConfig,)
_NODE_OPTIONS = (EvolvingGraphRecurrentConfig,)
REASONING_OPTIONS = (
    *_SHARED_OPTIONS,
    *_FULL_CONTEXT_OPTIONS,
    *_BERT_OPTIONS,
    *_SEQUENCE_OPTIONS,
    *_NODE_OPTIONS,
    *_LINEAR_OPTIONS,
    *_GPT_OPTIONS,
    *_BLOCK_OPTIONS,
)


def _supported_options(
    module_name: str, translation: bool = False
) -> tuple[type[RecurrentLayerConfig], ...]:
    # Encoder-decoder packages share one selector and must support both streams.
    family = module_name.partition(".")[2].partition(".")[0]
    if translation or family == "transformer":
        return _SHARED_OPTIONS
    if family == "gpt":
        return (*_SHARED_OPTIONS, *_SEQUENCE_OPTIONS, *_GPT_OPTIONS)
    options = (*_SHARED_OPTIONS, *_FULL_CONTEXT_OPTIONS)
    if family == "linears":
        options += _LINEAR_OPTIONS
    if family == "bert":
        options += _BERT_OPTIONS
    if family in {"bert", "vit", "mlp_mixer"}:
        options += (*_SEQUENCE_OPTIONS, *_NODE_OPTIONS)
    if family in {"linears", "experts", "parametric", "bert", "vit"}:
        options += _BLOCK_OPTIONS
    return options


def validate_package_option(option: object, module_name: str) -> None:
    """Apply the selector contract to typed Python overrides as well as CLI names."""
    if (
        isinstance(option, type)
        and option in REASONING_OPTIONS
        and option not in _supported_options(module_name)
    ):
        raise ValueError(
            f"{getattr(option, '__name__', option)} is not a compatible "
            f"recurrent_composition_option for {module_name}."
        )


def restrict_sequence_controls(namespace: dict[str, Any]) -> None:
    """Keep restoration conditions while excluding methods that own their sites."""
    supported = _supported_options(namespace["__name__"])
    fixed_sites = (
        GlobalWorkspaceRecurrentConfig,
        SegmentMemoryRecurrentConfig,
        LatentProgramRecurrentConfig,
        CallStackRecurrentConfig,
        AppendOnlyThoughtRecurrentConfig,
        DenoisedBlocksRecurrentConfig,
        PredictiveCorrectionRecurrentConfig,
    )
    compressible = tuple(option for option in supported if option not in fixed_sites)
    if compressible == supported:
        return
    methods = (
        RecurrentLayerConfig,
        TinyRecursiveModelRecurrentConfig,
        HierarchicalReasoningModelRecurrentConfig,
        *compressible,
    )
    rules = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    skipped = namespace.get("CONFIG_SCHEMA_SKIP_KEYS", ())
    # GPT's only two private-sequence methods own the stopping boundary.
    # The translation selectors have no such options.
    stopping = rules.get("DECODER_TOKEN_KL_THRESHOLD")
    if stopping is not None and AppendOnlyThoughtRecurrentConfig in supported:
        stopping["RECURRENT_COMPOSITION_OPTION"] = methods
    for key in namespace:
        if key.startswith("RECURRENT_COMPRESSION_") and key not in skipped:
            conditions = rules.setdefault(key, {})
            conditions["RECURRENT_FLAG"] = (True,)
            conditions["RECURRENT_COMPOSITION_OPTION"] = methods


def restrict_halting_controls(
    namespace: dict[str, Any], prefix: str = "RECURRENT_"
) -> None:
    """Apply the controller's restrictions to its visible projection fields."""
    rules = namespace["CONFIG_FIELD_APPLICABILITY"]
    enabled = rules.get(prefix + "STACK_HALTING_FLAG", {})
    if prefix + "COMPOSITION_OPTION" not in enabled:
        return
    skipped = namespace.get("CONFIG_SCHEMA_SKIP_KEYS", ())
    for key in namespace:
        if key in skipped:
            continue
        if key.startswith(prefix + "HALTING_") or key in (
            prefix + "MIN_STEPS",
            prefix + "PONDER_COST_WEIGHT",
        ):
            rules.setdefault(key, {}).update(enabled)


def bind_variant(
    option: type[RecurrentLayerConfig],
    stack: RecurrentLayerConfig,
    template: RecurrentLayerConfig | None,
) -> RecurrentLayerConfig:
    """Bind package-owned scheduling and width to the selected method."""
    if stack.block_config is None:
        raise ValueError("A reasoning option requires the package processing stack.")
    values = {
        field.name: getattr(stack, field.name) for field in fields(RecurrentLayerConfig)
    }
    if template is not None:
        if type(template) is not option:
            raise ValueError(
                "recurrent_variant_config must match recurrent_composition_option."
            )
        for field in fields(template):
            value = getattr(template, field.name)
            if field.name not in values:
                if field.name == "upper_block_config" and value is not None:
                    if not isinstance(value, ConfigBase) or isinstance(
                        value, RecurrentCompositionConfig
                    ):
                        raise ValueError(
                            "upper_block_config requires a non-recurrent transition."
                        )
                    _validate_caller(
                        "recurrent_variant_config.upper_block_config",
                        stack.block_config,
                        value,
                    )
                values[field.name] = deepcopy(value)
            elif value is None:
                continue
            elif field.name == "block_config":
                if not isinstance(value, ConfigBase) or isinstance(
                    value, RecurrentCompositionConfig
                ):
                    raise ValueError(
                        "recurrent_variant_config.block_config requires a non-recurrent transition."
                    )
                _validate_caller(
                    "recurrent_variant_config.block_config", stack.block_config, value
                )
                values[field.name] = deepcopy(value)
            else:
                raise ValueError(
                    f"Set {field.name} on the package, outside recurrent_variant_config."
                )
    bound = option(**values)
    if template is not None and template.block_config is not None:
        return bound  # The caller owns an explicitly supplied processor's limits.
    return _reserve_private_positions(bound)


def _reserve_private_positions(bound: RecurrentLayerConfig) -> RecurrentLayerConfig:
    """Size native package attention for augmented calls only, keeping public sites fixed."""
    if not isinstance(
        bound, (SegmentMemoryRecurrentConfig, DenoisedBlocksRecurrentConfig)
    ):
        return bound
    block = bound.block_config
    if block is None:
        return bound
    layer = _layer_model(block)
    if isinstance(layer, TransformerDecoderLayerConfig):
        attention = layer.self_attention_config
    elif isinstance(layer, TransformerEncoderLayerConfig):
        attention = layer.attention_config
    else:
        return bound
    length = getattr(attention, "target_sequence_length", None)
    if not isinstance(length, int):
        return bound
    if isinstance(bound, SegmentMemoryRecurrentConfig):
        required = min(length, bound.segment_length) + 2 * bound.memory_slots
    else:
        required = bound.block_slots
    if required <= length:
        return bound
    from models._sequence_expansion import with_expansion_attention_capacity

    block = with_expansion_attention_capacity(
        block, length, private_positions=required - length
    )
    return replace(bound, block_config=block)


def _layer_model(block: ConfigBase) -> ConfigBase | None:
    layer = block.layer_config if isinstance(block, LayerStackConfig) else block
    return getattr(layer, "layer_model_config", None)


def _validate_caller(key: str, template: ConfigBase, supplied: ConfigBase) -> None:
    # Pointwise layers preserve either stream. Sequence-aware blocks also
    # have to respect the package's layout, attention and context contract.
    if getattr(supplied, "batch_first_flag", None) is False:
        raise ValueError(f"{key} requires batch_first_flag=True for a package batch.")
    actual = _layer_model(supplied)
    if not isinstance(
        actual, (TransformerDecoderLayerConfig, TransformerEncoderLayerConfig)
    ):
        return
    expected = _layer_model(template)
    if isinstance(expected, TransformerDecoderLayerConfig):
        if not isinstance(actual, TransformerDecoderLayerConfig):
            raise ValueError(
                f"{key} must respect the decoder's causal attention contract."
            )
        if (
            actual.cross_attention_config is not None
            and expected.cross_attention_config is None
        ):
            raise ValueError(
                f"{key} requires decoder context unavailable in this package."
            )
        attention = actual.self_attention_config
        reference = expected.self_attention_config
    elif isinstance(expected, TransformerEncoderLayerConfig):
        if not isinstance(actual, TransformerEncoderLayerConfig):
            raise ValueError(f"{key} must respect the encoder's context contract.")
        attention = actual.attention_config
        reference = expected.attention_config
    else:
        raise ValueError(f"{key} requires a sequence block in a sequence stage.")
    if actual.embedding_dim != expected.embedding_dim:
        raise ValueError(f"{key} requires embedding_dim={expected.embedding_dim}.")
    layout = getattr(reference, "batch_first_flag", None)
    if (
        layout is not None
        and getattr(attention, "batch_first_flag", None) is not layout
    ):
        raise ValueError(f"{key} requires batch_first_flag={layout}.")
    # A token mixer has no causal mask setting and mixes all unmasked tokens.
    causal = getattr(reference, "causal_attention_mask_flag", False)
    if getattr(attention, "causal_attention_mask_flag", False) is not causal:
        raise ValueError(f"{key} requires causal_attention_mask_flag={causal}.")


@dataclass(frozen=True, kw_only=True)
class RecurrentRoleOptions:
    recurrent_high_block_config: ConfigBase | None = None
    recurrent_low_block_config: ConfigBase | None = None

    def validate_roles(self, enabled: bool, option: object, prefix: str = "") -> None:
        for field in fields(RecurrentRoleOptions):
            block = getattr(self, field.name)
            if block is None:
                continue
            key = prefix + field.name
            if (
                not enabled
                or not isinstance(option, type)
                or not issubclass(option, HierarchicalReasoningModelRecurrentConfig)
            ):
                raise ValueError(
                    f"{key} requires {prefix}recurrent_flag=True and "
                    f"{prefix}recurrent_composition_option=HierarchicalReasoningModelRecurrentConfig."
                )
            if not isinstance(block, ConfigBase):
                raise TypeError(f"{key} must be a ConfigBase instance.")
            if isinstance(block, RecurrentCompositionConfig):
                raise ValueError(f"{key} cannot be a nested recurrent composition.")

    def role_configs(self, template: ConfigBase) -> dict[str, ConfigBase]:
        result: dict[str, ConfigBase] = {}
        for field in fields(RecurrentRoleOptions):
            supplied = getattr(self, field.name)
            if supplied is not None:
                _validate_caller(field.name, template, supplied)
            result[field.name.removeprefix("recurrent_")] = (
                template if supplied is None else deepcopy(supplied)
            )
        return result


def scoped_roles(source: object, stage: str) -> dict[str, ConfigBase]:
    """Scoped non-null values take precedence over a broadcast role."""
    overrides: dict[str, ConfigBase] = {}
    for field in fields(RecurrentRoleOptions):
        key = f"{stage}_{field.name}"
        block = getattr(source, key.upper() if isinstance(source, ModuleType) else key)
        if block is not None:
            overrides[field.name] = block
    return overrides


def declare_role_options(
    namespace: dict[str, Any], *, translation: bool = False
) -> None:
    """Expose the same controls for each package-defined recurrent site."""
    hrm = HierarchicalReasoningModelRecurrentConfig
    trm = TinyRecursiveModelRecurrentConfig
    supported = _supported_options(namespace.get("__name__", ""), translation)
    for option in supported:
        namespace[option.__name__] = option
    # A solver, search or private sequence has its own completion rule.
    # Only methods yielding a complete answer at each step can be halted or
    # blended with the next depth by the shared runtime.
    own_completion = (
        AppendOnlyThoughtRecurrentConfig,
        CallStackRecurrentConfig,
        DenoisedBlocksRecurrentConfig,
        LatentProgramRecurrentConfig,
        FixedPointRecurrentConfig,
        FlowReasoningRecurrentConfig,
        GuidedParticlesRecurrentConfig,
    )
    per_step = tuple(option for option in supported if option not in own_completion)
    answer_options = (
        (RecurrentLayerConfig, hrm, trm, *per_step) if per_step != supported else ()
    )
    controls = {
        "COMPOSITION_OPTION": (),
        "INITIAL_ITERATIONS": (),
        "ITERATION_INCREMENT": (),
        "FORWARD_CALLS_BEFORE_ITERATION_INCREMENT": (),
        "SMOOTH_ITERATION_GROWTH_FLAG": answer_options,
        "NO_GRADIENT_TRANSITION_COUNT": (),
        "GRADIENT_TRANSITION_COUNT": (),
        "HIGH_CYCLES": (hrm,),
        "LOW_CYCLES": (hrm,),
        "INITIALIZATION_STANDARD_DEVIATION": (hrm, trm),
        "LATENT_UPDATES_PER_ANSWER_UPDATE": (trm,),
        "ANSWER_UPDATE_COUNT": (trm,),
        "MAX_STEPS": (RecurrentLayerConfig, *supported),
        "REINJECT_ORIGINAL_HIDDEN_FLAG": (RecurrentLayerConfig,),
    }
    skipped = namespace.get("CONFIG_SCHEMA_SKIP_KEYS", set())
    rules = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    required = namespace.setdefault("_REQUIRE_FIELD_APPLICABILITY", set())
    aliases = namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})
    objects = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
    for selector in tuple(namespace):
        if not selector.endswith("RECURRENT_COMPOSITION_OPTION"):
            continue
        prefix = selector.removesuffix("COMPOSITION_OPTION")
        flag = prefix + "FLAG"
        skipped.discard(flag)
        for suffix, options in controls.items():
            key = prefix + suffix
            if key in namespace:
                skipped.discard(key)
                rules[key] = {flag: (True,)}
                if options:
                    rules[key][selector] = options
        halting = prefix + "STACK_HALTING_FLAG"
        if answer_options and halting in namespace and halting not in skipped:
            rules.setdefault(halting, {}).update(
                {flag: (True,), selector: answer_options}
            )
            restrict_halting_controls(namespace, prefix)
        memory = prefix + "MEMORY_FLAG"
        if memory in namespace and memory not in skipped:
            memory_options = (
                MultiRateRecurrentConfig,
                GlobalWorkspaceRecurrentConfig,
                EnergyDescentRecurrentConfig,
                FlowReasoningRecurrentConfig,
                SegmentMemoryRecurrentConfig,
                EvolvingGraphRecurrentConfig,
                SynchronyRecurrentConfig,
            )
            rules[memory] = {
                flag: (True,),
                selector: (
                    RecurrentLayerConfig,
                    hrm,
                    trm,
                    *(option for option in supported if option in memory_options),
                ),
            }
        key = prefix + "VARIANT_CONFIG"
        namespace.setdefault(key, None)
        namespace["__annotations__"][key] = RecurrentLayerConfig | None
        aliases[key] = flag
        objects[key] = recurrent_config_types()
        rules[key] = {flag: (True,), selector: supported}
        required.add(key)
        scopes = (
            ("", "ENCODER_", "DECODER_")
            if translation and prefix == "RECURRENT_"
            else ("",)
        )
        for scope in scopes:
            for role in ("HIGH", "LOW"):
                key = f"{scope}{prefix}{role}_BLOCK_CONFIG"
                namespace.setdefault(key, None)
                namespace["__annotations__"][key] = ConfigBase | None
                aliases[key] = flag
                objects[key] = recurrent_config_types()
                rules[key] = {flag: (True,), selector: (hrm,)}
                required.add(key)
