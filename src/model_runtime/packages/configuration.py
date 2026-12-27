from __future__ import annotations

import inspect
import json
import math
from collections import ChainMap
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum, StrEnum
from types import ModuleType
from typing import Any, TypeAlias, cast

from emperor.config import ConfigBase
from model_runtime.packages.annotations import (
    annotation_classes,
    annotation_is_nullable,
    resolved_annotations,
)

_ConfigJson: TypeAlias = (
    bool | int | float | str | None | list["_ConfigJson"] | dict[str, "_ConfigJson"]
)

SKIP_CONFIG_KEYS = {
    "CONFIG_SCHEMA_SKIP_KEYS",
    "CONFIG_OVERRIDE_SKIP_KEYS",
    "DEFAULT_EXPERIMENT_TASK",
    "DATASET_OPTIONS_BY_TASK",
    "MONITOR_OPTIONS",
}

_ADDITIVE_BIAS_CONFIG_NAME = "AdditiveDynamicBiasConfig"
_MULTIPLICATIVE_BIAS_CONFIG_NAME = "MultiplicativeDynamicBiasConfig"
_GATED_BIAS_CONFIG_NAMES = {
    _ADDITIVE_BIAS_CONFIG_NAME,
    _MULTIPLICATIVE_BIAS_CONFIG_NAME,
}
_LEGACY_MULTIPLICATIVE_BIAS_ACTIVATIONS = {
    "SigmoidGatedDynamicBiasConfig": "SIGMOID",
    "TanhGatedDynamicBiasConfig": "TANH",
}
_LEGACY_OUTER_PRODUCT_GENERATOR_FLAGS = {
    "SingleModelDynamicWeightConfig": True,
    "DualModelDynamicWeightConfig": False,
}
_OUTER_PRODUCT_CONFIG_NAME = "OuterProductDynamicWeightConfig"


class ConfigValueError(ValueError):
    pass


_REGISTERED_OBJECT_TYPES: dict[str, type] = {}


def legacy_outer_product_option(name: str) -> tuple[str, bool] | None:
    share = _LEGACY_OUTER_PRODUCT_GENERATOR_FLAGS.get(name)
    return None if share is None else (_OUTER_PRODUCT_CONFIG_NAME, share)


def register_config_object_type(cls: type) -> None:
    """Make a trusted config or enum available to the JSON decoder in this process."""
    if not inspect.isclass(cls) or not (
        issubclass(cls, Enum) or (issubclass(cls, ConfigBase) and is_dataclass(cls))
    ):
        raise TypeError("Register a ConfigBase dataclass or an enum.")
    if _REGISTERED_OBJECT_TYPES.setdefault(cls.__name__, cls) is not cls:
        raise ConfigValueError(f"Duplicate config object name {cls.__name__!r}.")


def _object_type(namespace: Mapping[str, Any], name: str) -> Any:
    local = namespace.get(name)
    registered = _REGISTERED_OBJECT_TYPES.get(name)
    if registered is not None and local is not None and local is not registered:
        raise ConfigValueError(f"Ambiguous config object name {name!r}.")
    return local if local is not None else registered


def require_finite_learning_rate(config_key: str, value: object) -> None:
    if config_key.removeprefix("SEARCH_SPACE_") == "LEARNING_RATE":
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigValueError(f"{config_key} must be finite, got {value!r}")


def normalize_key(key: str) -> str:
    return key.strip().replace("-", "_").lower()


def config_key_to_flag(key: str) -> str:
    return "--" + key.lower().replace("_", "-")


def config_key_to_model_param(key: str) -> str:
    return key.lower()


def search_key_to_config_key(key: str) -> str:
    return "SEARCH_SPACE_" + normalize_key(key).upper()


def canonical_config_key(key: str) -> str:
    stripped_key = key.strip().replace("-", "_")
    if stripped_key.isupper():
        return stripped_key
    return normalize_key(key).upper()


def _is_supported_constant(value: Any) -> bool:
    return value is None or isinstance(value, (int, float, str, bool, Enum, type))


def iter_supported_config_keys(config_module: ModuleType) -> list[str]:
    module_skip_keys = {
        key
        for key in getattr(config_module, "CONFIG_OVERRIDE_SKIP_KEYS", ())
        if isinstance(key, str)
    }
    skip_keys = SKIP_CONFIG_KEYS | module_skip_keys
    return sorted(
        key
        for key, value in vars(config_module).items()
        if not key.startswith("_")
        and key.isupper()
        and not key.startswith("SEARCH_SPACE_")
        and key not in skip_keys
        and _is_supported_constant(value)
    )


def _bool_value(raw_value: str) -> bool:
    value = raw_value.lower()
    if value in {"true", "1", "yes", "y", "on"}:
        return True
    if value in {"false", "0", "no", "n", "off"}:
        return False
    raise ConfigValueError(f"expected a boolean value, got '{raw_value}'")


def _class_lookup(config_module: ModuleType, raw_value: str) -> type:
    value = raw_value.split(".")[-1]
    candidate = getattr(config_module, value, None)
    if inspect.isclass(candidate):
        return candidate
    raise ConfigValueError(f"unknown config class '{raw_value}'")


def _enum_lookup(enum_type: type[Enum], raw_value: str) -> Enum:
    value = raw_value.split(".")[-1]
    try:
        return enum_type[value]
    except KeyError as exc:
        if issubclass(enum_type, StrEnum):
            for member in enum_type:
                if member.value == value:
                    return member
        choices = ", ".join(enum_type.__members__)
        raise ConfigValueError(
            f"unknown {enum_type.__name__} value '{raw_value}'. Choices: {choices}"
        ) from exc


def _parse_from_annotation(
    config_module: ModuleType,
    annotation: Any,
    raw_value: str,
) -> Any:
    if raw_value.lower() in {"none", "null"}:
        return None
    classes = annotation_classes(annotation)
    enum_classes = [cls for cls in classes if issubclass(cls, Enum)]
    if enum_classes:
        try:
            parsed: Any = _enum_lookup(enum_classes[0], raw_value)
        except ConfigValueError as exc:
            if annotation_is_nullable(annotation):
                raise ConfigValueError(
                    f"{exc}. Use None to leave this optional setting unset."
                ) from exc
            raise
    elif bool in classes:
        parsed = _bool_value(raw_value)
    elif int in classes:
        parsed = int(raw_value)
    elif float in classes:
        parsed = float(raw_value)
    elif str in classes:
        parsed = raw_value
    elif classes:
        parsed = _class_lookup(config_module, raw_value)
    else:
        parsed = raw_value
    return parsed


def _parse_from_list_value(
    config_module: ModuleType,
    values: list[Any],
    raw_value: str,
) -> Any:
    sample = next((value for value in values if value is not None), None)
    if sample is None:
        return raw_value
    return _parse_from_current_value(config_module, sample, None, raw_value)


def _parse_from_current_value(
    config_module: ModuleType,
    current_value: Any,
    annotation: Any,
    raw_value: str,
) -> Any:
    if raw_value.lower() in {"none", "null"}:
        return None
    if isinstance(current_value, list):
        return _parse_from_list_value(
            config_module,
            cast(list[Any], current_value),
            raw_value,
        )
    if isinstance(current_value, bool):
        parsed: Any = _bool_value(raw_value)
    elif isinstance(current_value, int) and not isinstance(current_value, bool):
        parsed = int(raw_value)
    elif isinstance(current_value, float):
        parsed = float(raw_value)
    elif isinstance(current_value, Enum):
        parsed = _enum_lookup(type(current_value), raw_value)
    elif isinstance(current_value, str):
        parsed = raw_value
    elif inspect.isclass(current_value):
        parsed = _class_lookup(config_module, raw_value)
    elif current_value is None:
        parsed = _parse_from_annotation(config_module, annotation, raw_value)
    else:
        parsed = raw_value
    return parsed


def parse_config_value(
    config_module: ModuleType,
    key: str,
    raw_value: str,
) -> Any:
    annotation = resolved_annotations(config_module).get(key)
    if key.endswith("GATE_COMPOSITION_OPTION"):
        from model_runtime.packages._gate_fields import parse_gate_selector

        return parse_gate_selector(config_module, key, raw_value)
    bias_selector = (
        key.endswith("BIAS_OPTION")
        and not key.endswith("LAST_LAYER_BIAS_OPTION")
        and any(hasattr(config_module, name) for name in _GATED_BIAS_CONFIG_NAMES)
    )
    if bias_selector:
        owner, _, name = raw_value.rpartition(".")
        config_name = owner.rsplit(".", 1)[-1]
        if config_name in _GATED_BIAS_CONFIG_NAMES:
            activation = name
        elif name == _ADDITIVE_BIAS_CONFIG_NAME:
            config_name = name
            activation = "DISABLED"
        else:
            config_name = _MULTIPLICATIVE_BIAS_CONFIG_NAME
            activation = _LEGACY_MULTIPLICATIVE_BIAS_ACTIVATIONS.get(name)
        if activation is not None and hasattr(config_module, config_name):
            from emperor.layers import ActivationOptions

            config_type = getattr(config_module, config_name)
            return config_type(
                gate_activation=_enum_lookup(ActivationOptions, activation)
            )
    if raw_value.lstrip().startswith("{") and (
        bias_selector
        or any(
            issubclass(candidate, ConfigBase)
            for candidate in annotation_classes(annotation)
        )
    ):
        try:
            payload = cast(_ConfigJson, json.loads(raw_value))
            extra_types = getattr(config_module, "_CONFIG_OBJECT_TYPES", {}).get(
                key, {}
            )
            return _parse_config_object(
                ChainMap(vars(config_module), extra_types), payload
            )
        except (TypeError, ValueError) as exc:
            raise ConfigValueError(
                f"Invalid configuration object for {key}: {exc}"
            ) from exc
    parsed = _parse_from_current_value(
        config_module,
        getattr(config_module, key, None),
        annotation,
        raw_value,
    )
    require_finite_learning_rate(key, parsed)
    return parsed


def _parse_config_object(namespace: Mapping[str, Any], value: _ConfigJson) -> object:
    if isinstance(value, dict):
        if "type" in value:
            return _construct_config(namespace, value)
        if len(value) == 1:
            return _decode_tag(namespace, value)
        raise ConfigValueError("Configuration objects require a string 'type' field.")
    if isinstance(value, list):
        return [_parse_config_object(namespace, item) for item in value]
    if isinstance(value, str) and "." in value:
        enum_name, member = value.rsplit(".", 1)
        enum_type = _object_type(namespace, enum_name)
        if inspect.isclass(enum_type) and issubclass(enum_type, Enum):
            return _enum_lookup(enum_type, member)
    return value


def _parse_field(
    namespace: Mapping[str, Any], value: _ConfigJson, annotation: Any
) -> object:
    # Browser JSON numbers have no distinct integer and float representations.
    # Convert only for unambiguous float fields, leaving booleans and unions alone.
    if type(value) is int and (
        annotation in ("float", "float | None", "None | float")
        or annotation_classes(annotation) == [float]
    ):
        return float(value)
    return _parse_config_object(namespace, value)


def _decode_tag(namespace: Mapping[str, Any], value: dict[str, _ConfigJson]) -> object:
    if isinstance(items := value.get("$tuple"), list):
        return tuple(_parse_config_object(namespace, item) for item in items)
    if isinstance(mapping := value.get("$dict"), dict):
        return {
            key: _parse_config_object(namespace, item) for key, item in mapping.items()
        }
    if isinstance(literal := value.get("$string"), str):
        return literal
    if isinstance(dtype := value.get("$dtype"), str):
        import torch

        candidate = vars(torch).get(dtype)
        if isinstance(candidate, torch.dtype):
            return candidate
        raise ConfigValueError(f"Unknown torch dtype {dtype!r}.")
    if isinstance(class_name := value.get("$class"), str):
        candidate = _object_type(namespace, class_name)
        if inspect.isclass(candidate) and issubclass(candidate, ConfigBase):
            return candidate
        raise ConfigValueError(f"Unknown configuration class {class_name!r}.")
    raise ConfigValueError("Configuration objects require a string 'type' field.")


def _config_arguments(
    namespace: Mapping[str, Any],
    value: dict[str, _ConfigJson],
    config_type: type[ConfigBase],
) -> dict[str, Any]:
    supplied = value.keys() - {"type"}
    declared = {field.name: field.type for field in fields(config_type) if field.init}
    unknown = supplied - declared.keys()
    if unknown:
        raise ConfigValueError(f"Unknown {value['type']} fields: {sorted(unknown)}")
    arguments = {
        key: _parse_field(namespace, value[key], declared[key]) for key in supplied
    }
    model = arguments.get("model_config")
    if model is not None and config_type.__name__.endswith("GateConfig"):
        from emperor.layers import GateCompositionConfig

        if issubclass(config_type, GateCompositionConfig) and not isinstance(
            model, ConfigBase
        ):
            raise ConfigValueError(
                f"{config_type.__name__}.model_config requires a ConfigBase instance."
            )
    return arguments


def _construct_config(
    namespace: Mapping[str, Any], value: dict[str, _ConfigJson]
) -> ConfigBase:
    name = value.get("type")
    if not isinstance(name, str):
        raise ConfigValueError("Configuration objects require a string 'type' field.")
    type_name = name.rsplit(".", 1)[-1]
    legacy_gate = _LEGACY_MULTIPLICATIVE_BIAS_ACTIVATIONS.get(type_name)
    legacy_share_flag = _LEGACY_OUTER_PRODUCT_GENERATOR_FLAGS.get(type_name)
    if legacy_gate is not None:
        type_name = _MULTIPLICATIVE_BIAS_CONFIG_NAME
    if legacy_share_flag is not None:
        type_name = _OUTER_PRODUCT_CONFIG_NAME
    if type_name in (
        "BroadcastSumDynamicWeightConfig",
        "LowRankDynamicWeightConfig",
        "DiagonallyModulatedLowRankDynamicWeightConfig",
    ):
        legacy_share_flag = False
    from model_runtime.packages._gate_fields import gate_json_namespace

    namespace = gate_json_namespace(namespace, type_name)
    config_type = _object_type(namespace, type_name)
    if not inspect.isclass(config_type):
        raise ConfigValueError(f"unknown config class '{name}'")
    if not issubclass(config_type, ConfigBase):
        raise ConfigValueError(f"{name} is not a configuration class.")
    if type_name == "DiagonallyModulatedLowRankDynamicWeightConfig":
        value = _migrate_legacy_config_factor_sources(value)
    arguments = _config_arguments(namespace, value, config_type)
    if legacy_share_flag is not None:
        arguments.setdefault("share_generator_flag", legacy_share_flag)
    if (legacy_gate is not None or type_name in _GATED_BIAS_CONFIG_NAMES) and (
        "gate_activation" not in arguments
    ):
        from emperor.layers import ActivationOptions

        arguments["gate_activation"] = ActivationOptions[legacy_gate or "DISABLED"]
    return config_type(**arguments)


def _migrate_legacy_config_factor_sources(
    value: dict[str, _ConfigJson],
) -> dict[str, _ConfigJson]:
    legacy_keys = ("input_factor_source", "output_factor_source")
    if value.keys().isdisjoint(legacy_keys):
        return value

    default_source = "LowRankFactorSourceOptions.GENERATED"
    sources = [value.get(key) for key in legacy_keys]
    input_source, output_source = (
        default_source if source is None else source for source in sources
    )
    if (
        input_source != output_source
        or value.get("factor_source", input_source) != input_source
    ):
        raise ConfigValueError(
            "Legacy low-rank factor sources disagree. Remove the per-factor settings "
            "and set factor_source to GENERATED or SHARED_PARAMETER."
        )
    migrated = {key: item for key, item in value.items() if key not in legacy_keys}
    migrated["factor_source"] = input_source
    return migrated


def _owns_activation(value: ConfigBase, shared: object) -> bool:
    from emperor.layers import ActivationOptions, GateCompositionConfig, LayerConfig

    if not isinstance(value, LayerConfig):
        return False
    gate = value.gate_config if value.gate_config is not None else shared
    if not isinstance(gate, GateCompositionConfig) or not gate.owns_value_activation():
        return False
    ungated = value.resolved_for_gate(gate, selected=False)
    if ungated.activation is not ActivationOptions.DISABLED:
        raise ConfigValueError(
            f"{type(gate).__name__} has a derived activation for ungated layers "
            "that cannot round-trip in config JSON. Serialize the sparse Runtime "
            "Defaults overrides instead."
        )
    return True


def _config_json_value(value: object, shared: object = None) -> object:
    if isinstance(value, ConfigBase):
        inherited_activation = _owns_activation(value, shared)
        return {
            "type": type(value).__name__,
            **{
                field.name: _config_json_value(
                    getattr(value, field.name),
                    getattr(value, "shared_gate_config", None)
                    if field.name == "layer_config"
                    else None,
                )
                for field in fields(value)
                if field.init
                and not (inherited_activation and field.name == "activation")
                and (
                    getattr(value, field.name) is not None or field.default is not None
                )
            },
        }
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, tuple):
        return {
            "$tuple": [
                _config_json_value(item) for item in cast(tuple[object, ...], value)
            ]
        }
    if isinstance(value, list):
        return [_config_json_value(item) for item in cast(Sequence[object], value)]
    if isinstance(value, dict):
        members = cast(dict[object, object], value)
        if not all(isinstance(key, str) for key in members):
            raise TypeError("Configuration mappings require string keys.")
        return {
            "$dict": {key: _config_json_value(item) for key, item in members.items()}
        }
    return _encode_scalar(value)


def _encode_scalar(value: object) -> object:
    if isinstance(value, str) and "." in value:
        return {"$string": value}
    if isinstance(value, type) and issubclass(value, ConfigBase):
        return {"$class": value.__name__}
    if value is not None and not isinstance(value, (bool, int, float, str)):
        import torch

        if isinstance(value, torch.dtype):
            return {"$dtype": str(value).removeprefix("torch.")}
        raise TypeError(f"Unsupported field type {type(cast(object, value)).__name__}.")
    return value


def abstract_config_class_error(candidate: type) -> str | None:
    try:
        if not issubclass(candidate, ConfigBase):
            return None
    except TypeError:
        return None
    try:
        instance = candidate()
    except TypeError:
        return None
    try:
        instance.registry_owner()
    except (NotImplementedError, ValueError) as exc:
        return str(exc)
    return None


def _encode_config(value: ConfigBase) -> str:
    try:
        payload = cast(dict[str, object], _config_json_value(value))
        if (
            isinstance(config_name := payload.get("type"), str)
            and config_name in _GATED_BIAS_CONFIG_NAMES
            and payload.keys() == {"type", "gate_activation"}
            and isinstance(activation := payload["gate_activation"], str)
            and activation.startswith("ActivationOptions.")
        ):
            activation_name = activation.rsplit(".", 1)[-1]
            if (
                config_name == _ADDITIVE_BIAS_CONFIG_NAME
                and activation_name == "DISABLED"
            ):
                return config_name
            return f"{config_name}.{activation_name}"
        return json.dumps(payload, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigValueError(
            f"Cannot serialize {type(value).__name__}: {exc}"
        ) from exc


def serialize_config_value(value: Any) -> bool | int | float | str | None:
    if isinstance(value, ConfigBase):
        return _encode_config(value)
    if isinstance(value, Enum) and value.name.lower() in {"none", "null"}:
        return f"{type(value).__name__}.{value.name}"
    if hasattr(value, "name"):
        return value.name
    if isinstance(value, type):
        return value.__name__
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


__all__ = [
    "ConfigValueError",
    "SKIP_CONFIG_KEYS",
    "abstract_config_class_error",
    "canonical_config_key",
    "config_key_to_flag",
    "config_key_to_model_param",
    "iter_supported_config_keys",
    "normalize_key",
    "parse_config_value",
    "register_config_object_type",
    "search_key_to_config_key",
    "serialize_config_value",
]
