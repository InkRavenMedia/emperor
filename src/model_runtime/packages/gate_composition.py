from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, is_dataclass
from enum import Enum
from functools import cache, wraps
from types import MappingProxyType, ModuleType
from typing import Any, ParamSpec, TypeVar

from emperor.config import ConfigBase
from emperor.layers import (
    AdaptiveActivationGateConfig,
    BilinearGateConfig,
    GateCompositionConfig,
    GateConfig,
    GatePlacementOptions,
    GEGLUGateConfig,
    GLUGateConfig,
    MishGLUGateConfig,
    ParallelGateConfig,
    PartialGateConfig,
    ReGLUGateConfig,
    ResidualMultiplicativeGateConfig,
    SinGLUGateConfig,
    SwiGLUGateConfig,
    TanhGLUGateConfig,
)
from model_runtime.packages._gate_fields import BROADCAST
from model_runtime.packages._gate_fields import SELECTOR as SELECTOR
from model_runtime.packages._gate_fields import gate_parent as gate_parent
from model_runtime.packages._gate_fields import gate_setting as gate_setting
from model_runtime.packages.configuration import (
    register_config_object_type,
    serialize_config_value,
)
from model_runtime.packages.runtime_values import runtime_default_mapping

GATE_COMPOSITIONS: tuple[type[GateCompositionConfig], ...] = (
    GateConfig,
    ParallelGateConfig,
    GLUGateConfig,
    SwiGLUGateConfig,
    GEGLUGateConfig,
    ReGLUGateConfig,
    BilinearGateConfig,
    SinGLUGateConfig,
    TanhGLUGateConfig,
    MishGLUGateConfig,
    ResidualMultiplicativeGateConfig,
    PartialGateConfig,
    AdaptiveActivationGateConfig,
)
_SWITCH = "stack_gate_flag"
_Args = ParamSpec("_Args")
_Runtime = TypeVar("_Runtime")


@cache
def gate_object_types() -> Mapping[str, type]:
    import emperor.augmentations.adaptive_parameters as adaptive_parameters
    import emperor.layers as layers
    import emperor.linears as linears

    return MappingProxyType(
        {
            name: cls
            for module in (layers, linears, adaptive_parameters)
            for name in module.__all__
            if isinstance(cls := getattr(module, name), type)
            and (
                issubclass(cls, Enum)
                or (issubclass(cls, ConfigBase) and is_dataclass(cls))
            )
            and not inspect.isabstract(cls)
        }
    )


def declare_gate_composition(
    namespace: dict[str, Any],
    *,
    inherit_activation: tuple[str, ...] = (),
    main_gates_feed_forward: bool = False,
) -> None:
    sources = {scope + SELECTOR: "stack_activation" for scope in inherit_activation}
    if main_gates_feed_forward:
        sources[SELECTOR] = "ff_stack_activation"
    namespace["_GATE_ACTIVATION_SOURCES"] = sources
    annotations = namespace["__annotations__"]
    aliases = namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})
    axes = namespace.setdefault("_EXPLICIT_SEARCH_AXES", {})
    hidden = namespace.get("CONFIG_SCHEMA_SKIP_KEYS", set())
    for choice in (*GATE_COMPOSITIONS, GatePlacementOptions):
        register_config_object_type(choice)
    for flag in tuple(namespace):
        if not flag.endswith(_SWITCH.upper()):
            continue
        scope = flag.removesuffix(_SWITCH.upper())
        key = scope + SELECTOR.upper()
        namespace[key] = None
        annotations[key] = type[GateCompositionConfig] | None
        aliases[key] = flag
        axes[key] = GATE_COMPOSITIONS
        hidden.difference_update(
            {
                flag,
                scope + "STACK_ACTIVATION",
                scope + "GATE_OPTION",
                scope + "GATE_ACTIVATION",
                scope + "SHARED_GATE_CONFIG",
                *(k for k in hidden if k.startswith(scope + "GATE_STACK_")),
            }
        )
        if scope.endswith("RECURRENT_"):
            hidden.discard(scope + "FLAG")


def _gate_paths(config: ModuleType, scope: str) -> tuple[str, ...]:
    prefix = scope.removesuffix("recurrent_")
    paths = tuple(
        path + scope.removeprefix(prefix)
        for path in BROADCAST.get(prefix, ())
        if hasattr(config, (path + _SWITCH).upper())
    )
    return paths or (scope,)


def _check_gate_ownership(
    choice: type[GateCompositionConfig],
    key: str,
    scope: str,
    supplied: Mapping[str, Any],
) -> None:
    owned = {
        "stack_activation": not scope.endswith("recurrent_")
        and choice.owns_value_activation(),
        "gate_activation": choice.owns_gate_activation(),
        "gate_option": choice.owns_operation(),
    }
    for suffix, fixed in owned.items():
        field = scope + suffix
        if fixed and field in supplied:
            raise ValueError(
                f"{key}={choice.__name__} conflicts with explicitly "
                f"supplied {field}={serialize_config_value(supplied[field])}. "
                f"Clear {field} to inherit the composition."
            )


@dataclass(frozen=True, slots=True)
class _GateBindings:
    config: ModuleType
    supplied: Mapping[str, Any]
    check_enabled: bool

    def enabled(self, scope: str, suffix: str) -> bool:
        key = scope + suffix
        if key in self.supplied:
            return self.supplied[key] is True
        parent = gate_parent(scope)
        if parent is not None and parent + suffix in self.supplied:
            return self.supplied[parent + suffix] is True
        return getattr(self.config, key.upper(), False) is True

    def validate_shared(self, key: str, choice: GateCompositionConfig) -> None:
        scope = key.removesuffix("shared_gate_config")
        if (
            self.enabled(scope, _SWITCH)
            or self.supplied.get(scope + SELECTOR) is not None
        ):
            raise ValueError(f"{key} and {scope}stack_gate_flag are mutually exclusive")
        _check_gate_ownership(type(choice), key, scope, self.supplied)

    def validate_path(
        self, key: str, path: str, choice: type[GateCompositionConfig]
    ) -> None:
        parent = gate_parent(path)
        for source in (path, parent) if parent is not None else (path,):
            selector = source + SELECTOR
            if (
                selector in self.supplied
                and self.supplied[selector] is not choice
                and (source == path or self.supplied[selector] is not None)
            ):
                raise ValueError(
                    f"{key}={choice.__name__} conflicts with "
                    f"{selector}={serialize_config_value(self.supplied[selector])} on {path}"
                )
            _check_gate_ownership(choice, key, source, self.supplied)

    def validate_selector(self, key: str, choice: type[GateCompositionConfig]) -> None:
        if not hasattr(self.config, key.upper()) or not any(
            choice is known for known in GATE_COMPOSITIONS
        ):
            raise ValueError(
                f"{key} must select a supported GateCompositionConfig class"
            )
        scope = key.removesuffix(SELECTOR)
        recurrent = scope.endswith("recurrent_")
        active = False
        for path in _gate_paths(self.config, scope):
            if path != scope and self.supplied.get(path + _SWITCH) is False:
                continue
            if self.check_enabled and (
                not self.enabled(path, _SWITCH)
                or (recurrent and not self.enabled(path, "flag"))
            ):
                continue
            active = True
            self.validate_path(key, path, choice)
        if self.check_enabled and not active:
            condition = scope + _SWITCH
            if recurrent:
                condition += " and " + scope + "flag"
            raise ValueError(f"{key}={choice.__name__} requires enabled {condition}")
        sources = getattr(self.config, "_GATE_ACTIVATION_SOURCES", {})
        inherited = sources.get(key)
        if (
            inherited is not None
            and choice.owns_value_activation()
            and inherited in self.supplied
        ):
            raise ValueError(
                f"{key}={choice.__name__} conflicts with inherited "
                f"{inherited}={serialize_config_value(self.supplied[inherited])}. "
                f"Clear {inherited} to inherit the composition."
            )
        if (
            scope in ("", "ff_")
            and SELECTOR in sources
            and self.enabled("", _SWITCH)
            and self.enabled("ff_", _SWITCH)
        ):
            raise ValueError(
                f"{key} cannot combine stack_gate_flag with ff_stack_gate_flag"
            )


def validate_gate_compositions(
    config: ModuleType, supplied: Mapping[str, Any], *, check_enabled: bool = True
) -> None:
    bindings = _GateBindings(config, supplied, check_enabled)
    for key, choice in supplied.items():
        if key.endswith("shared_gate_config") and isinstance(
            choice, GateCompositionConfig
        ):
            bindings.validate_shared(key, choice)
        elif key.endswith(SELECTOR) and choice is not None:
            bindings.validate_selector(key, choice)


def normalize_gate_stacks(
    config: ModuleType, values: Mapping[str, Any]
) -> dict[str, Any]:
    resolved = dict(values)
    bindings = _GateBindings(config, values, True)
    terminal = "gate_stack_apply_output_postprocessing_flag"
    independent = "gate_stack_independent_flag"
    for key, choice in values.items():
        if not key.endswith(SELECTOR) or choice is None or not choice.parallel():
            continue
        for path in _gate_paths(config, key.removesuffix(SELECTOR)):
            field = path + terminal
            if not hasattr(config, field.upper()) or not bindings.enabled(
                path, _SWITCH
            ):
                continue
            parent = gate_parent(path)
            source = parent + terminal if parent and field not in values else field
            if source not in values:
                resolved[field] = False
            elif values[source] is True and not bindings.enabled(path, independent):
                raise ValueError(f"{source}=True requires {path}{independent}=True.")
    return resolved


def bind_gate_composition(
    config: ModuleType,
) -> Callable[[Callable[_Args, _Runtime]], Callable[_Args, _Runtime]]:
    def decorate(bind: Callable[_Args, _Runtime]) -> Callable[_Args, _Runtime]:
        signature = inspect.signature(bind)
        first = next(iter(signature.parameters))

        @wraps(bind)
        def checked(*args: _Args.args, **kwargs: _Args.kwargs) -> _Runtime:
            bound = signature.bind(*args, **kwargs)
            values = runtime_default_mapping(
                bound.arguments.get(first), package=config.__name__.rpartition(".")[0]
            )
            source = bound.arguments.get("config_module", config)
            from_defaults = bound.arguments.get("base") is None
            validate_gate_compositions(source, values, check_enabled=from_defaults)
            if from_defaults and any(key.endswith(SELECTOR) for key in values):
                bound.arguments[first] = normalize_gate_stacks(source, values)
            return bind(*bound.args, **bound.kwargs)

        return checked

    return decorate
