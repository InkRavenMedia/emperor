from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from model_runtime.packages.gate_composition import bind_gate_composition
from model_runtime.packages.runtime_values import validate_runtime_default_values
from models._expert_mixture import validate_expert_gate_targets
from models._recurrent_compression import bind_sequence_options

from . import config
from ._builder_adapter import expert_linear_builder_kwargs_from_flat
from .runtime_options import RuntimeOptions


@bind_gate_composition(config)
@bind_sequence_options(config)
def runtime_from_flat(values: Mapping[str, object] | None = None) -> RuntimeOptions:
    validate_expert_gate_targets(values, config)
    return RuntimeOptions(
        expert_linear_builder_kwargs_from_flat(
            validate_runtime_default_values(
                values,
                package="models.bert.expert_linear",
                config_module=config,
            ),
            config,
        )
    )


DEFAULT_RUNTIME: Final = runtime_from_flat()

__all__ = ["DEFAULT_RUNTIME", "runtime_from_flat"]
