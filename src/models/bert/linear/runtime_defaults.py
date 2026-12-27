from __future__ import annotations

from dataclasses import fields, replace
from types import ModuleType
from typing import Any, Final

import models.bert.linear.config as config
from model_runtime.packages.gate_composition import bind_gate_composition
from model_runtime.packages.runtime_values import validate_runtime_default_value_types
from model_runtime.packages.soft_moe import resolve_soft_moe_runtime_defaults
from models._recurrent_compression import (
    bind_sequence_options,
    sequence_options_from_config,
)
from models.bert.linear._builder_adapter import linear_builder_kwargs_from_flat
from models.bert.linear._config_defaults import linears_recurrent_controller_options
from models.bert.linear.runtime_options import RuntimeOptions

_RUNTIME_FIELDS = {field.name for field in fields(RuntimeOptions)}


def _base_runtime(config_module: ModuleType) -> RuntimeOptions:
    return RuntimeOptions(
        batch_size=config_module.BATCH_SIZE,
        learning_rate=config_module.LEARNING_RATE,
        input_dim=config_module.INPUT_DIM,
        output_dim=config_module.OUTPUT_DIM,
        sequence_length=config_module.SEQUENCE_LENGTH,
        embedding_options=None,
        encoder_options=None,
        positional_embedding_options=None,
        attention_options=None,
        feed_forward_options=None,
        mlm_head_options=None,
        nsp_head_options=None,
        attention_projection_stack_options=None,
        attention_projection_layer_controller_options=None,
        attention_projection_dynamic_memory_options=None,
        attention_projection_recurrent_controller_options=None,
        feed_forward_stack_options=None,
        feed_forward_layer_controller_options=None,
        feed_forward_dynamic_memory_options=None,
        feed_forward_recurrent_controller_options=None,
        stack_options=None,
        submodule_stack_options=None,
        layer_controller_options=None,
        dynamic_memory_options=None,
        recurrent_controller_options=None,
    )


def _runtime_with_fields(
    runtime: RuntimeOptions,
    builder_options: dict[str, Any],
) -> RuntimeOptions:
    unknown = set(builder_options) - _RUNTIME_FIELDS
    if unknown:
        name = sorted(unknown)[0]
        raise TypeError(
            "BertLinearConfigBuilder.__init__() got an unexpected keyword "
            f"argument {name!r}"
        )
    return replace(runtime, **builder_options)


@bind_gate_composition(config)
@bind_sequence_options(config)
def runtime_from_flat(
    flat_kwargs: dict[str, Any] | None = None,
    config_module: ModuleType = config,
) -> RuntimeOptions:
    values = flat_kwargs or {}
    validate_runtime_default_value_types(
        values,
        package="models.bert.linear",
        config_module=config_module,
    )
    values = resolve_soft_moe_runtime_defaults(values, config_module)
    return _runtime_with_fields(
        _base_runtime(config_module),
        linear_builder_kwargs_from_flat(values, config_module),
    )


def runtime_from_config(config_module: ModuleType = config) -> RuntimeOptions:
    return replace(
        _base_runtime(config_module),
        recurrent_controller_options=linears_recurrent_controller_options(
            config_module, "main"
        ),
        **sequence_options_from_config(config_module),
    )


DEFAULT_RUNTIME: Final[RuntimeOptions] = runtime_from_config()


__all__ = [
    "DEFAULT_RUNTIME",
    "runtime_from_config",
    "runtime_from_flat",
]
