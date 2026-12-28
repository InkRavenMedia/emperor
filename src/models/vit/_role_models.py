"""ViT projection controls shared by ACT predictors and Attention Residual readers."""

from dataclasses import replace
from operator import getitem
from types import ModuleType
from typing import Annotated, Any, cast

from emperor.halting import AdaptiveComputationTimeConfig, HaltingConfig
from emperor.layers import (
    AttentionResidualConfig,
    LastLayerBiasOptions,
    LayerStack,
    LayerStackConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronSequenceRoutingOptions
from model_runtime.packages.configuration_metadata import Section
from model_runtime.packages.runtime_values import validate_runtime_default_values
from models._adaptive_config_types import adaptive_config_types
from models._cluster_controls import (
    PROJECTION_STACK_OPTIONS,
    configure_projection_stack,
)
from models._projection_model import ProjectionModelOptions, projection_stack_config
from models._recurrent_compression import sequence_updates
from models._recurrent_roles import restrict_halting_controls
from models._runtime_binding import bind_runtime_options
from models.vit._role_adaptive import (
    adaptive_projection,
    declare_role_adaptive,
    pop_role_adaptive,
)


def declare_role_models(namespace: dict[str, Any]) -> None:
    annotations = namespace["__annotations__"]
    rules = namespace["CONFIG_FIELD_APPLICABILITY"]
    skipped = namespace.get("CONFIG_SCHEMA_SKIP_KEYS", set())
    skipped.difference_update(
        {
            "RECURRENT_HALTING_HIDDEN_STATE_MODE",
            "RECURRENT_MIN_STEPS",
            "RECURRENT_PONDER_COST_WEIGHT",
        }
    )
    selected = namespace["_CONFIG_ENUM_CHOICES"]
    query_choices = selected["RESIDUAL_QUERY_MODEL_OPTION"]
    cluster_query = {
        "CLUSTER_FLAG": (True,),
        "CLUSTER_ROUTING_MODE": (NeuronSequenceRoutingOptions.LEARNED,),
        "CLUSTER_ATTENTION_RESIDUAL_FLAG": (True,),
    }
    for role, conditions, title in (
        ("RECURRENT_HALTING", rules["RECURRENT_HALTING_MODEL_CONFIG"], "Nucleus ACT"),
        (
            "RESIDUAL_QUERY",
            rules["RESIDUAL_QUERY_MODEL_OPTION"],
            "Nucleus residual query",
        ),
        ("CLUSTER_RESIDUAL_QUERY", cluster_query, "Route residual query"),
    ):
        section = Section((title, "Projection"))
        selector = f"{role}_MODEL_OPTION"
        if selector not in namespace:
            namespace[selector] = None
            annotations[selector] = Annotated[ProjectionModelOptions | None, section]
            selected[selector] = query_choices
            rules[selector] = conditions
        for suffix, kind in PROJECTION_STACK_OPTIONS.items():
            if suffix.startswith("RESIDUAL_"):
                continue
            key = f"{role}_STACK_{suffix}"
            if key not in namespace:
                namespace[key] = None
                annotations[key] = getitem(cast(Any, Annotated), (kind, section))
                choices = (
                    query_choices
                    if suffix == "BIAS_FLAG"
                    else (
                        ProjectionModelOptions.LINEAR_STACK,
                        ProjectionModelOptions.ADAPTIVE_LINEAR,
                    )
                )
                rules[key] = {**conditions, selector: choices}
            else:
                skipped.discard(key)
        if role == "CLUSTER_RESIDUAL_QUERY":
            key = f"{role}_MODEL_CONFIG"
            namespace[key] = None
            annotations[key] = Annotated[
                LayerStackConfig | LinearLayerConfig | None, section
            ]
            namespace["_CONFIG_OBJECT_TYPES"][key] = adaptive_config_types()
            rules[key] = {**conditions, selector: (None,)}
    declare_role_adaptive(namespace)
    restrict_halting_controls(namespace)


def _stack_values(
    stack: str, values: dict[str, Any], source: ModuleType
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for suffix in PROJECTION_STACK_OPTIONS:
        key = stack + suffix.lower()
        default = (
            None
            if suffix.startswith("RESIDUAL_")
            else getattr(source, key.upper(), None)
        )
        value = values.get(key, default)
        if value is not None:
            overrides[key.upper()] = value
    return overrides


def _resolve_role(prefix: str, values: dict[str, Any], source: ModuleType) -> None:
    selector = prefix + "model_option"
    config_key = prefix + "model_config"
    selection = values.get(selector, getattr(source, selector.upper()))
    custom = values.get(config_key, getattr(source, config_key.upper()))
    kind = selection.name if selection else None
    inner_query = prefix == "residual_query_"
    cluster_gate = prefix == "cluster_halting_"
    stack = prefix + "stack_"
    overrides = _stack_values(stack, values, source)

    # Existing unscoped inner queries inherit the package residual stack.
    if inner_query and not overrides:
        return
    supplied = pop_role_adaptive(prefix, values, source)
    # Neutral opt-outs must not activate a different projection family.
    adaptive = next(
        (
            key
            for key, value in supplied.items()
            if value is not None
            and not (value is False and getattr(source, key.upper()) is False)
        ),
        None,
    )
    if adaptive and kind != "ADAPTIVE_LINEAR":
        raise ValueError(f"{adaptive} requires {selector}=ADAPTIVE_LINEAR.")
    if custom is not None and selection is not None:
        raise ValueError(f"Choose either {config_key} or {selector}.")
    if (
        cluster_gate
        and not adaptive
        and kind != "LINEAR_STACK"
        and source.CLUSTER_HALTING_WEIGHT_OPTION is None
    ):
        # Preserve the original linear and outer-product shortcuts and the
        # supported structured stack + cluster_halting_stack_* overlay.
        return
    if prefix == "recurrent_halting_" and selection is None:
        if custom is not None and overrides:
            raise ValueError(
                "Choose either recurrent_halting_model_config or the recurrent_halting_stack_* controls."
            )
        return
    if kind == "RECURRENT_LINEAR":
        raise ValueError(f"{selector} does not support RECURRENT_LINEAR.")
    for field in PROJECTION_STACK_OPTIONS:
        values.pop(stack + field.lower(), None)
    values.pop(selector, None)
    if inner_query and getattr(source, selector.upper()) is not None:
        values[selector] = None
    if kind is None:
        if overrides:
            raise ValueError(
                f"{stack} controls require {selector}=LINEAR_STACK or ADAPTIVE_LINEAR."
            )
        return
    if prefix.endswith("halting_"):
        if (
            values.get(prefix + "option", getattr(source, prefix.upper() + "OPTION"))
            is not AdaptiveComputationTimeConfig
        ):
            raise ValueError(f"{selector} requires AdaptiveComputationTimeConfig.")
        if prefix == "recurrent_halting_":
            if values.pop(stack + "independent_flag", None) is False:
                raise ValueError(
                    f"{selector} defines its own stack. Omit {stack}independent_flag or set it to True."
                )
        elif any(
            values.get(prefix + "model_generator_" + field) is not None
            for field in ("depth", "width")
        ):
            raise ValueError(
                "cluster_halting_model_generator_depth and width only apply to the legacy outer-product shortcut."
            )
    values[config_key] = _projection(
        prefix,
        kind,
        values.get("hidden_dim", source.HIDDEN_DIM),
        overrides,
        supplied,
        source,
    )


def _projection(
    prefix: str,
    kind: str,
    width: int,
    overrides: dict[str, Any],
    supplied: dict[str, Any],
    source: ModuleType,
) -> LayerStackConfig | LinearLayerConfig:
    stack = prefix + "stack_"
    if kind == "ADAPTIVE_LINEAR":
        weight = prefix + "weight_option"
        if (
            supplied.get(weight + "_flag", getattr(source, weight.upper() + "_FLAG"))
            and supplied.get(weight, getattr(source, weight.upper())) is None
        ):
            raise ValueError(
                f"Set {weight} explicitly for adaptive controls with generated weights."
            )
    bias = overrides.get(stack.upper() + "BIAS_FLAG", True)
    if kind == "LINEAR" and overrides.keys() - {stack.upper() + "BIAS_FLAG"}:
        raise ValueError(f"Use {prefix}model_option=LINEAR_STACK for stack controls.")
    linear = (
        adaptive_projection(prefix, supplied, source, bias_flag=bias)
        if kind == "ADAPTIVE_LINEAR"
        else LinearLayerConfig(bias_flag=bias)
    )
    template = projection_stack_config(linear, num_layers=1, hidden_dim=width)
    model = configure_projection_stack(template, stack.upper(), overrides)
    assert isinstance(model, LayerStackConfig)
    if (
        model.num_layers == 1
        and model.last_layer_bias_option is LastLayerBiasOptions.DISABLED
        and supplied.get(
            prefix + "bias_option_flag",
            getattr(source, prefix.upper() + "BIAS_OPTION_FLAG"),
        )
    ):
        raise ValueError(
            f"{prefix}bias_option_flag requires at least one layer with bias enabled."
        )
    if prefix.endswith("halting_"):
        return HaltingConfig.scalar_gate_stack(model, width)
    return linear if kind == "LINEAR" else model


def _validate_query(
    key: str, model: LayerStackConfig | LinearLayerConfig, width: int
) -> None:
    if model.input_dim not in (None, width) or model.output_dim not in (None, width):
        raise ValueError(f"{key} input_dim and output_dim must match the model width.")
    query = AttentionResidualConfig(
        residual_dim=width, block_size=1, rms_norm_epsilon=1e-6, model_config=model
    )
    owner: Any = query.registry_owner()
    owner.VALIDATOR.validate_config(query)
    if isinstance(model, LayerStackConfig):
        LayerStack.VALIDATOR.validate_config(
            replace(model, input_dim=width, output_dim=width)
        )


def _vit_updates(
    values: dict[str, Any], source: ModuleType, base: Any
) -> dict[str, Any]:
    prefixes = (
        "recurrent_halting_",
        "cluster_halting_",
        "residual_query_",
        "cluster_residual_query_",
    )
    controls = {key: value for key, value in values.items() if key.startswith(prefixes)}
    if controls or any(
        getattr(source, prefix.upper() + "MODEL_OPTION") is not None
        for prefix in prefixes
    ):
        validate_runtime_default_values(
            controls, package=source.__name__, config_module=source
        )
        for prefix in prefixes:
            _resolve_role(prefix, values, source)
        for key in (
            "cluster_residual_query_model_config",
            "residual_query_model_config",
        ):
            model = values.get(key)
            if model is not None:
                _validate_query(key, model, values.get("hidden_dim", source.HIDDEN_DIM))
    return sequence_updates(values, source, base)


def bind_role_options(config: ModuleType):
    return bind_runtime_options(config, _vit_updates)
