"""Package-level role selection and constraints imposed by the caller."""

from copy import deepcopy
from dataclasses import dataclass, fields
from types import ModuleType
from typing import Any

from emperor.config import ConfigBase
from emperor.layers import (
    HierarchicalReasoningModelRecurrentConfig,
    LayerStackConfig,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.transformer import (
    TransformerDecoderLayerConfig,
    TransformerEncoderLayerConfig,
)
from models._adaptive_config_types import recurrent_config_types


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

    def validate_roles(
        self, enabled: bool, option: type[RecurrentCompositionConfig], prefix: str = ""
    ) -> None:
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
        result = {}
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
    overrides = {}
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
    controls = {
        "COMPOSITION_OPTION": (),
        "INITIAL_ITERATIONS": (),
        "ITERATION_INCREMENT": (),
        "FORWARD_CALLS_BEFORE_ITERATION_INCREMENT": (),
        "SMOOTH_ITERATION_GROWTH_FLAG": (),
        "NO_GRADIENT_TRANSITION_COUNT": (),
        "GRADIENT_TRANSITION_COUNT": (),
        "HIGH_CYCLES": (hrm,),
        "LOW_CYCLES": (hrm,),
        "INITIALIZATION_STANDARD_DEVIATION": (hrm, trm),
        "LATENT_UPDATES_PER_ANSWER_UPDATE": (trm,),
        "ANSWER_UPDATE_COUNT": (trm,),
        "MAX_STEPS": (RecurrentLayerConfig,),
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
