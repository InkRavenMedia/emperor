from collections.abc import Mapping
from types import ModuleType
from typing import Any

from model_runtime.packages.configuration import ConfigValueError, normalize_key

SELECTOR = "gate_composition_option"
BROADCAST = {
    "attn_": ("encoder_attn_", "decoder_self_attn_", "decoder_cross_attn_"),
    "ff_": ("encoder_ff_", "decoder_ff_"),
}


def gate_setting(key: str) -> bool:
    key = normalize_key(key)
    if key.endswith(SELECTOR):
        return True
    for suffix in (
        "stack_gate_flag",
        "gate_option",
        "gate_activation",
        "stack_activation",
        "gate_stack_apply_output_postprocessing_flag",
    ):
        if key.endswith(suffix):
            scope = key.removesuffix(suffix).removesuffix("recurrent_")
            return (
                scope
                in (
                    "",
                    "attn_",
                    "ff_",
                    "router_",
                    "expert_",
                    "token_mixer_",
                    "channel_mixer_",
                )
                or gate_parent(scope) is not None
            )
    return False


def gate_parent(scope: str) -> str | None:
    prefix = scope.removesuffix("recurrent_")
    for parent, paths in BROADCAST.items():
        if prefix in paths:
            return parent + scope.removeprefix(prefix)
    return None


def validate_gate_edits(config: ModuleType, edits: Mapping[str, object]) -> None:
    if any(key.endswith(SELECTOR) for key in edits):
        from model_runtime.packages.gate_composition import validate_gate_compositions

        validate_gate_compositions(config, edits, check_enabled=False)


def gate_json_namespace(namespace: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if name.endswith("GateConfig"):
        from model_runtime.packages.gate_composition import gate_object_types

        trusted = gate_object_types()
        if name in trusted:
            return {**trusted, **namespace}
    return namespace


def parse_gate_selector(
    config_module: ModuleType, key: str, raw_value: str
) -> type | None:
    if raw_value.lower() in {"none", "null"}:
        return None
    choices = getattr(config_module, "_EXPLICIT_SEARCH_AXES", {}).get(key, ())
    for choice in choices:
        if raw_value == choice.__name__:
            return choice
    raise ConfigValueError(
        f"Unknown gate composition {raw_value!r} for {key}. "
        f"Choices: {', '.join(choice.__name__ for choice in choices)}."
    )
