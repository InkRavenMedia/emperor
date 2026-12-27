from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from model_runtime.packages.gate_composition import bind_gate_composition
from model_runtime.packages.runtime_values import validate_runtime_default_values
from models._expert_mixture import validate_expert_gate_targets
from models.vit._residual_query import resolve_encoder_options
from models.vit._role_models import bind_role_options

from . import config
from ._builder_adapter import expert_linear_builder_kwargs_from_flat
from .runtime_options import RuntimeOptions


@bind_gate_composition(config)
@bind_role_options(config)
def runtime_from_flat(values: Mapping[str, object] | None = None) -> RuntimeOptions:
    validate_expert_gate_targets(values, config)
    validated = validate_runtime_default_values(
        values,
        package="models.vit.expert_linear",
        config_module=config,
    )
    builder_options, query = resolve_encoder_options(
        validated, config, expert_linear_builder_kwargs_from_flat
    )
    return RuntimeOptions(builder_options, **query)


DEFAULT_RUNTIME: Final = runtime_from_flat()

__all__ = ["DEFAULT_RUNTIME", "runtime_from_flat"]
