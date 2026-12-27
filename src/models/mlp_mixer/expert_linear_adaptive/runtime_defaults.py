from __future__ import annotations

from dataclasses import fields, replace
from types import ModuleType
from typing import Final

import models.mlp_mixer.expert_linear_adaptive.config as config
from model_runtime.packages.gate_composition import bind_gate_composition
from model_runtime.packages.runtime_values import validate_runtime_default_values
from model_runtime.packages.soft_moe import resolve_soft_moe_runtime_defaults
from models._cluster_config import pop_optional_cluster_options
from models._recurrent_compression import (
    bind_sequence_options,
    compression_from_config,
)
from models.mlp_mixer.expert_linear_adaptive.runtime_options import RuntimeOptions

_PACKAGE = "models.mlp_mixer.expert_linear_adaptive"
_RUNTIME_FIELDS = {field.name for field in fields(RuntimeOptions)}
_INHERITED_RUNTIME_FIELDS = {
    "stack_activation": (
        "token_mixer_stack_activation",
        "channel_mixer_stack_activation",
    ),
    "stack_bias_flag": ("router_bias_flag",),
}


def _runtime_updates(values: dict[str, object]) -> dict[str, object]:
    updates = {key: value for key, value in values.items() if key in _RUNTIME_FIELDS}
    for source, targets in _INHERITED_RUNTIME_FIELDS.items():
        if source not in values:
            continue
        for target in targets:
            if target not in values:
                updates[target] = values[source]
    return updates


def runtime_from_config(config_module: ModuleType = config) -> RuntimeOptions:
    return RuntimeOptions(
        recurrent_compression_config=compression_from_config(config_module),
        **{
            field.name: getattr(config_module, field.name.upper())
            for field in fields(RuntimeOptions)
            if field.name not in ("recurrent_compression_config", "cluster_options")
        },
    )


@bind_gate_composition(config)
@bind_sequence_options(config)
def runtime_from_flat(
    flat_kwargs: dict[str, object] | None = None,
    config_module: ModuleType = config,
) -> RuntimeOptions:
    values = validate_runtime_default_values(
        flat_kwargs,
        package=_PACKAGE,
        config_module=config_module,
    )
    values = resolve_soft_moe_runtime_defaults(values, config_module)
    cluster = pop_optional_cluster_options(values, config_module)
    runtime_updates = _runtime_updates(values)
    return replace(
        runtime_from_config(config_module), cluster_options=cluster, **runtime_updates
    )


DEFAULT_RUNTIME: Final[RuntimeOptions] = runtime_from_flat()

__all__ = ["DEFAULT_RUNTIME", "runtime_from_config", "runtime_from_flat"]
