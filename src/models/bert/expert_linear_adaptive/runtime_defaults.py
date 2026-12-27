from typing import Final

from model_runtime.packages.gate_composition import bind_gate_composition
from models._recurrent_compression import bind_sequence_options
from models.bert.expert_linear_adaptive._option_resolution import (
    expert_linear_adaptive_builder_kwargs_from_flat as expert_linear_adaptive_builder_kwargs_from_flat,
)
from models.bert.expert_linear_adaptive._option_resolution import (
    expert_linear_builder_kwargs_from_flat as expert_linear_builder_kwargs_from_flat,
)
from models.bert.expert_linear_adaptive._option_resolution import (
    runtime_from_flat,
)
from models.bert.expert_linear_adaptive.runtime_options import RuntimeOptions

from . import config

runtime_from_flat = bind_gate_composition(config)(
    bind_sequence_options(config)(runtime_from_flat)
)

DEFAULT_RUNTIME: Final[RuntimeOptions] = runtime_from_flat()

__all__ = ["DEFAULT_RUNTIME", "runtime_from_flat"]
